"""
On-the-wire message protocol for the coordinator <-> worker dance.

This module contains only plain dataclasses and one ``Enum``. No mpi4py
import. The reasons are practical:

* ``mpi4py.bcast`` and ``mpi4py.gather`` pickle Python objects
  automatically. The protocol layer just needs to define what those
  objects look like; the transport is handled elsewhere.
* Keeping this module dependency-free lets us unit-test the message
  shapes against a fake comm (see ``tests/test_phase6``) without
  needing a real MPI runtime — important for CI and for any developer
  who doesn't have ``mpirun`` installed.

There are three message families:

1. **Load assignment** (rank 0 → each worker). Carries the list of CSV
   paths a worker is responsible for. Sent via ``comm.scatter`` so each
   rank gets exactly one envelope.

2. **Query command** (rank 0 → all workers, broadcast). The envelope
   carries one of three things: a ``SearchQuery``, an ``AnalysisQuery``,
   or a shutdown sentinel. We use a single broadcast type with a tagged
   payload rather than separate broadcasts per command kind, because:
     * one bcast per turn keeps the worker's main loop a single statement;
     * the tag lives in the message so the worker knows which gather/reduce
       comes next without an out-of-band coordination message.

3. **Search result** (workers → rank 0, gather). Each worker's
   ``SearchResult`` from Phase 4 is the payload directly — no extra
   envelope. mpi4py's ``comm.gather`` returns a list indexed by rank
   on rank 0 and ``None`` on the other ranks, which is exactly the
   shape the aggregator expects.

Analysis results travel by a different path: workers send a numpy
``int64`` array via ``MPI.Reduce(op=MPI.SUM)``, the coordinator
allocates a same-shape array as the destination, and the array contents
ARE the message. No envelope needed at all — see
``coordinator.aggregate_analysis`` for how the two reduced arrays are
folded into an :class:`AnalysisResult`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Union

from ..models import AnalysisQuery, SearchQuery


# ---------------------------------------------------------------------------
# Command kind tag
# ---------------------------------------------------------------------------

class CommandKind(str, Enum):
    """
    Tag carried by every coordinator-to-workers broadcast.

    Using ``str`` as the enum value base means the tag survives pickling
    cleanly (``str`` enums are stable across processes and versions) and
    yields legible debug output ("CommandKind.SEARCH" rather than a
    bare integer).
    """

    SEARCH = "search"          # payload: SearchQuery
    ANALYSIS = "analysis"      # payload: AnalysisQuery
    SHUTDOWN = "shutdown"      # payload: None


# ---------------------------------------------------------------------------
# Load-phase scatter envelope
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class LoadAssignment:
    """
    The slice of the dataset a single worker is responsible for.

    Sent via ``comm.scatter`` — the coordinator builds one envelope per
    rank (including rank 0, which gets an empty one because it does not
    own a shard) and the scatter delivers exactly one to each.

    ``files`` is a list of ``Path``. Path objects pickle cleanly via
    their ``str`` representation; we accept the small redundancy of
    storing absolute paths over the wire (each worker is presumed to be
    on a machine that can see them — for clusters with shared storage
    that's a given). On clusters without shared storage the user must
    pre-stage data identically on every node, which is the normal
    convention and outside this layer's scope.

    ``rank`` is stamped so a worker can sanity-check it received the
    right envelope. Mismatch is treated as a bug, not a recoverable
    error.
    """

    rank: int
    files: list[Path] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Query-phase broadcast envelope
# ---------------------------------------------------------------------------

QueryPayload = Union[SearchQuery, AnalysisQuery, None]


@dataclass(slots=True)
class Command:
    """
    Wrapper broadcast to all workers each turn of the query loop.

    Workers branch on ``kind`` to decide which engine function to call
    and which result-transport (gather vs. reduce) follows. Holding the
    kind in the same message that carries the payload eliminates the
    need for any out-of-band sequencing — workers always know what
    comes next from the message they just received.
    """

    kind: CommandKind
    payload: QueryPayload = None

    # ---- convenience constructors ------------------------------------

    @classmethod
    def search(cls, query: SearchQuery) -> "Command":
        """Build a SEARCH command. Payload type is enforced by mypy."""
        return cls(kind=CommandKind.SEARCH, payload=query)

    @classmethod
    def analysis(cls, query: AnalysisQuery) -> "Command":
        """Build an ANALYSIS command."""
        return cls(kind=CommandKind.ANALYSIS, payload=query)

    @classmethod
    def shutdown(cls) -> "Command":
        """Build the SHUTDOWN sentinel. Tells workers to break their loop."""
        return cls(kind=CommandKind.SHUTDOWN, payload=None)

    # ---- introspection -----------------------------------------------

    def is_shutdown(self) -> bool:
        return self.kind == CommandKind.SHUTDOWN
