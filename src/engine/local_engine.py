"""
The per-shard search engine.

This module is the seam between the storage layer (``Shard``) and the MPI
layer (Phase 6). Every worker calls :func:`run_search` exactly once per
incoming search request; the function packages the shard's response into a
``SearchResult`` envelope with two pieces of metadata the coordinator
wants:

* ``worker_rank``  — so the coordinator can attribute results in CLI
  diagnostics ("rank 2 returned 412 rows in 31 ms");
* ``elapsed_ms``   — wall-clock time spent filtering on this shard, used
  by the report to demonstrate parallel speedup.

We could have done all of this inline in ``mpi/worker.py`` — but pulling it
into a free function buys us two things:

1. The MPI layer stays focused on transport and synchronization. Filtering
   and timing are domain concerns; transport is plumbing.
2. The engine is single-process testable. We can hand ``run_search`` a
   shard and a query, and assert on the populated envelope without
   spinning up MPI at all.

There is no MPI import here. Deliberately. The MPI layer imports the
engine, never the other way around.
"""

from __future__ import annotations

import time

from ..models import SearchQuery, SearchResult
from ..storage import Shard


def run_search(
    shard: Shard,
    query: SearchQuery,
    *,
    worker_rank: int,
) -> SearchResult:
    """
    Execute ``query`` against ``shard`` and return a populated envelope.

    Parameters
    ----------
    shard
        The local data slice owned by this worker.
    query
        The search filter as broadcast by the coordinator. Assumed to be
        already-normalized — the CLI runs ``normalize_make`` / ``normalize_model``
        before sending the query, and the shard's records are normalized
        at parse time. We do not re-normalize here.
    worker_rank
        The MPI rank of the worker that owns this shard. Stamped onto the
        result so the coordinator can label aggregated output. Pass 0 in
        single-process tests.

    Returns
    -------
    SearchResult
        ``rows`` contains the matching records in shard-stable order.
        ``scanned`` is the total length of the shard — useful for the
        report's "selectivity" discussion (rows_matched / rows_scanned).
        ``elapsed_ms`` is the wall time spent inside :meth:`Shard.search`.

    Notes
    -----
    We deliberately report ``scanned = len(shard)`` rather than the size
    of the candidate set the index returned. The metric the coordinator
    needs is "how big is the shard you searched?" — the index trick is
    an implementation detail the user doesn't care about, and conflating
    the two would make selectivity reports lie.
    """
    t0 = time.monotonic()
    rows = shard.search(query)
    elapsed_ms = (time.monotonic() - t0) * 1000.0

    return SearchResult(
        worker_rank=worker_rank,
        rows=rows,
        scanned=len(shard),
        elapsed_ms=elapsed_ms,
    )
