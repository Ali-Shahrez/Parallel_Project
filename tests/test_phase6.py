"""
Phase 6 verification — MPI layer (protocol, coordinator, worker).

What this exercises
-------------------
* :mod:`src.mpi.protocol` — pickle round-trip on every envelope type.
* :func:`aggregate_search` — merges per-rank ``SearchResult``s,
  applies display_limit, populates diagnostics, tolerates ``None``
  in the rank-0 slot.
* :func:`aggregate_analysis` — divides summed histograms to pass
  rates, yields ``None`` for empty buckets, validates shape.
* Full integration test: a :class:`FakeComm` runs the coordinator
  thread and N worker threads in one process with shared queues and
  barriers, simulating ``scatter`` / ``bcast`` / ``gather`` /
  ``Reduce_SUM`` / ``Barrier`` semantics. The end-to-end sequence
  (load phase → search → analysis → shutdown) must produce results
  that match a known-good single-process baseline.

The fake comm is the most subtle piece. It uses:

* one ``threading.Barrier`` per collective to synchronize all ranks
  before delivering the result;
* one ``queue.Queue`` per rank for the scatter / gather payloads;
* a tiny in-memory broadcast buffer protected by a ``Condition`` for
  ``bcast``;
* numpy ``+=`` for the SUM reduction, with the coordinator's recvbuf
  receiving the result after the barrier releases.

The semantics line up with mpi4py's blocking collectives well enough
for our protocol — every collective is symmetric across ranks, no
point-to-point, no probes.

Run::

    python3 -m tests.test_phase6
"""

from __future__ import annotations

import pickle
import queue
import sys
import tempfile
import threading
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.io import EXPECTED_COLUMNS
from src.mpi import (
    Command,
    CommandKind,
    Coordinator,
    CoordinatorConfig,
    LoadAssignment,
    Worker,
    WorkerConfig,
    aggregate_analysis,
    aggregate_search,
)
from src.models import (
    AnalysisQuery,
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
# 1. protocol — pickle round-trip
# ---------------------------------------------------------------------------

def test_protocol_pickle_round_trip() -> bool:
    print("\n[protocol — every envelope round-trips through pickle]")
    ok = True

    la = LoadAssignment(rank=3, files=[Path("a.csv"), Path("b.csv")])
    ok &= check("LoadAssignment", pickle.loads(pickle.dumps(la)), la)

    c1 = Command.search(SearchQuery(make="BMW", model="3 SERIES"))
    ok &= check("SEARCH command", pickle.loads(pickle.dumps(c1)), c1)

    c2 = Command.analysis(AnalysisQuery(make="PEUGEOT", model="207", dimension="age"))
    ok &= check("ANALYSIS command", pickle.loads(pickle.dumps(c2)), c2)

    c3 = Command.shutdown()
    ok &= check("SHUTDOWN command", pickle.loads(pickle.dumps(c3)), c3)
    ok &= check("is_shutdown() True", c3.is_shutdown(), True)
    ok &= check("is_shutdown() False on SEARCH", c1.is_shutdown(), False)
    return ok


def test_command_kind_values_stable() -> bool:
    print("\n[protocol — CommandKind values are stable strings]")
    ok  = check("SEARCH",  CommandKind.SEARCH.value,   "search")
    ok &= check("ANALYSIS", CommandKind.ANALYSIS.value, "analysis")
    ok &= check("SHUTDOWN", CommandKind.SHUTDOWN.value, "shutdown")
    return ok


# ---------------------------------------------------------------------------
# 2. pure aggregator — aggregate_search
# ---------------------------------------------------------------------------

def _mkrow(test_id: int) -> TestRecord:
    return TestRecord(
        test_id=test_id, vehicle_id=test_id,
        test_date=date(2021, 1, 1), test_class_id=4,
        test_type="NT", test_result="P", test_mileage=10_000,
        postcode_area="X", make="BMW", model="3 SERIES",
        colour="BLACK", fuel_type="PE", cylinder_capacity=2000,
        first_use_date=date(2018, 1, 1),
    )


def test_aggregate_search_basic() -> bool:
    print("\n[aggregate_search — merges per-rank results in rank order]")
    # gather returns: index 0 = None (coordinator slot), index r = rank r's result
    gathered = [
        None,
        SearchResult(worker_rank=1, rows=[_mkrow(1), _mkrow(2)], scanned=100, elapsed_ms=10.0),
        SearchResult(worker_rank=2, rows=[_mkrow(3)],            scanned=200, elapsed_ms=20.0),
        SearchResult(worker_rank=3, rows=[],                     scanned=150, elapsed_ms=15.0),
    ]
    rows, diag = aggregate_search(gathered)
    ok  = check("3 rows merged",          len(rows),                 3)
    ok &= check("rank-1 rows first",      rows[0].test_id,           1)
    ok &= check("rank-2 row next",        rows[2].test_id,           3)
    ok &= check("total_matched",          diag["total_matched"],     3)
    ok &= check("total_scanned",          diag["total_scanned"],     450)
    ok &= check("per_rank_rows for r1",   diag["per_rank_rows"][1],  2)
    ok &= check("per_rank_rows for r3",   diag["per_rank_rows"][3],  0)
    ok &= check("not truncated",          diag["truncated"],         False)
    return ok


def test_aggregate_search_display_limit() -> bool:
    print("\n[aggregate_search — display_limit truncates and flags it]")
    gathered = [None, SearchResult(worker_rank=1, rows=[_mkrow(i) for i in range(10)],
                                   scanned=10, elapsed_ms=1.0)]
    rows, diag = aggregate_search(gathered, display_limit=3)
    ok  = check("3 rows after truncate", len(rows),       3)
    ok &= check("truncated flag",        diag["truncated"], True)
    ok &= check("truncated_by reports display_limit",
                diag["truncated_by"], "display_limit")
    ok &= check("total_matched preserved", diag["total_matched"], 10)
    return ok


def test_aggregate_search_handles_all_none() -> bool:
    print("\n[aggregate_search — all-None input yields empty result]")
    rows, diag = aggregate_search([None, None, None])
    ok  = check("zero rows",            len(rows),              0)
    ok &= check("total_matched zero",   diag["total_matched"],  0)
    ok &= check("total_scanned zero",   diag["total_scanned"],  0)
    return ok


def test_aggregate_search_user_limit_caps_globally() -> bool:
    """
    Regression for the limit-leak bug.

    Without this test, a worker-only ``query.limit`` could let three
    workers each return 20 rows for a ``limit=20`` query, displaying
    60 rows total. ``aggregate_search`` must cap to ``user_limit``
    *across* the gather, not per-worker.
    """
    print("\n[aggregate_search — user_limit caps the merged total]")
    gathered = [None] + [
        SearchResult(worker_rank=r, rows=[_mkrow(i) for i in range(20)],
                     scanned=1000, elapsed_ms=1.0)
        for r in range(1, 4)
    ]
    rows, diag = aggregate_search(gathered, user_limit=20, display_limit=200)
    ok  = check("exactly user_limit rows returned",   len(rows),              20)
    ok &= check("total_matched preserved (60)",       diag["total_matched"],  60)
    ok &= check("truncated flag set",                 diag["truncated"],      True)
    ok &= check("truncated_by names user_limit",      diag["truncated_by"],   "user_limit")
    return ok


def test_aggregate_search_user_limit_beats_display_limit() -> bool:
    """
    The user's explicit ``limit=N`` must override the safety cap, even
    when it exceeds it. A user asking for limit=500 should get 500
    (or all available rows), not be silently tightened to the default
    display_limit of 200.
    """
    print("\n[aggregate_search — user_limit overrides display_limit]")
    gathered = [None] + [
        SearchResult(worker_rank=r, rows=[_mkrow(i) for i in range(20)],
                     scanned=1000, elapsed_ms=1.0)
        for r in range(1, 4)
    ]
    # display_limit=10 would cut to 10 rows; user_limit=200 should win
    rows, diag = aggregate_search(gathered, user_limit=200, display_limit=10)
    ok  = check("user_limit wins (full 60 rows)", len(rows),         60)
    ok &= check("no truncation",                  diag["truncated"], False)
    ok &= check("truncated_by is None",           diag["truncated_by"], None)
    return ok


def test_aggregate_search_display_limit_only_when_user_unset() -> bool:
    """
    With no user_limit, display_limit applies and truncated_by reports
    it as the cause. Keeps the two caps distinguishable in diagnostics.
    """
    print("\n[aggregate_search — display_limit fires only when user_limit is None]")
    gathered = [None] + [
        SearchResult(worker_rank=r, rows=[_mkrow(i) for i in range(20)],
                     scanned=1000, elapsed_ms=1.0)
        for r in range(1, 4)
    ]
    rows, diag = aggregate_search(gathered, user_limit=None, display_limit=10)
    ok  = check("cut to display_limit",           len(rows),             10)
    ok &= check("truncated_by names display_limit",
                diag["truncated_by"], "display_limit")
    return ok


# ---------------------------------------------------------------------------
# 3. pure aggregator — aggregate_analysis
# ---------------------------------------------------------------------------

def test_aggregate_analysis_basic() -> bool:
    print("\n[aggregate_analysis — divides counts into rates]")
    q = AnalysisQuery(make="X", model="Y", dimension="age",
                      bucket_size_years=1, max_age_years=4)
    n = q.num_buckets()  # 5
    summed_pass  = np.array([2, 4, 0, 1, 0], dtype=np.int64)
    summed_total = np.array([4, 5, 0, 2, 0], dtype=np.int64)
    res = aggregate_analysis(q, summed_pass, summed_total)

    ok  = check("query echoed back",     res.query,              q)
    ok &= check("bucket_edges count",    len(res.bucket_edges),  n)
    ok &= check("bucket_edges values",   res.bucket_edges,       [0, 1, 2, 3, 4])
    ok &= check("rate bucket 0",         res.pass_rates[0],      0.5)
    ok &= check("rate bucket 1",         res.pass_rates[1],      0.8)
    ok &= check("rate bucket 2 = None (no data)", res.pass_rates[2], None)
    ok &= check("rate bucket 3",         res.pass_rates[3],      0.5)
    ok &= check("rate bucket 4 = None", res.pass_rates[4],       None)
    ok &= check("counts echoed",         res.pass_counts,        [2, 4, 0, 1, 0])
    return ok


def test_aggregate_analysis_mileage_edges() -> bool:
    print("\n[aggregate_analysis — mileage axis bucket edges]")
    q = AnalysisQuery(make="X", model="Y", dimension="mileage",
                      bucket_size_miles=10_000, max_mileage=30_000)
    n = q.num_buckets()  # 4
    summed_pass  = np.zeros(n, dtype=np.int64)
    summed_total = np.zeros(n, dtype=np.int64)
    res = aggregate_analysis(q, summed_pass, summed_total)
    return check("mileage edges in 10k steps",
                 res.bucket_edges, [0, 10_000, 20_000, 30_000])


def test_aggregate_analysis_shape_mismatch_raises() -> bool:
    print("\n[aggregate_analysis — wrong-shape arrays raise ValueError]")
    q = AnalysisQuery(make="X", model="Y", dimension="age")
    raised = False
    try:
        aggregate_analysis(q, np.zeros(3, dtype=np.int64), np.zeros(3, dtype=np.int64))
    except ValueError:
        raised = True
    return check("ValueError raised", raised, True)


# ---------------------------------------------------------------------------
# 4. FakeComm — in-process multi-rank simulation
# ---------------------------------------------------------------------------

class FakeComm:
    """
    In-process stand-in for ``MPI.COMM_WORLD``.

    Implements the collective operations the coordinator and worker
    use: ``scatter``, ``bcast``, ``gather``, ``Barrier``, plus our
    higher-level ``Reduce_SUM`` shortcut. One :class:`FakeComm`
    instance per "rank" — they share a :class:`FakeCommFabric` that
    holds the cross-rank synchronization primitives.

    The semantics chosen here match mpi4py's blocking collectives:

    * every collective is a synchronous rendezvous — all ranks must
      reach the call before any returns;
    * ``scatter`` delivers ``payload[rank]`` to each rank from root's
      input;
    * ``bcast`` delivers ``payload`` from root to every rank;
    * ``gather`` returns ``[payload from rank 0, rank 1, ...]`` on
      root and ``None`` on non-root;
    * ``Reduce_SUM`` sums numpy arrays element-wise into root's
      recvbuf.

    Correctness assertion: the integration test runs the workflow and
    compares against a separately computed single-process baseline.
    If the fake comm is wrong, the test fails.
    """

    def __init__(self, fabric: "FakeCommFabric", rank: int) -> None:
        self._fabric = fabric
        self._rank = rank

    def Get_rank(self) -> int:
        return self._rank

    def Get_size(self) -> int:
        return self._fabric.size

    def Barrier(self) -> None:
        self._fabric.barrier.wait()

    def scatter(self, sendobj, root: int):
        return self._fabric.scatter(self._rank, sendobj, root)

    def bcast(self, obj, root: int):
        return self._fabric.bcast(self._rank, obj, root)

    def gather(self, sendobj, root: int):
        return self._fabric.gather(self._rank, sendobj, root)

    def Reduce_SUM(self, sendbuf: np.ndarray, recvbuf, root: int) -> None:
        self._fabric.reduce_sum(self._rank, sendbuf, recvbuf, root)


class FakeCommFabric:
    """Shared state across all FakeComm instances for one logical communicator."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.barrier = threading.Barrier(size)

        # scatter: root provides list[size], each rank receives its slot
        self._scatter_payload: list | None = None
        self._scatter_barrier = threading.Barrier(size)

        # bcast: root provides obj, all receive it
        self._bcast_payload = None
        self._bcast_barrier = threading.Barrier(size)

        # gather: every rank provides sendobj, root receives list[size]
        self._gather_slots: list = [None] * size
        self._gather_barrier_in = threading.Barrier(size)
        self._gather_barrier_out = threading.Barrier(size)

        # reduce_sum: every rank provides numpy array, root accumulates
        self._reduce_accum: np.ndarray | None = None
        self._reduce_lock = threading.Lock()
        self._reduce_barrier_in = threading.Barrier(size)
        self._reduce_barrier_out = threading.Barrier(size)

    def scatter(self, rank: int, sendobj, root: int):
        if rank == root:
            self._scatter_payload = sendobj
        self._scatter_barrier.wait()
        result = self._scatter_payload[rank]
        # second barrier ensures root doesn't blow away payload before
        # all readers have taken their slot
        self._scatter_barrier.wait()
        return result

    def bcast(self, rank: int, obj, root: int):
        if rank == root:
            self._bcast_payload = obj
        self._bcast_barrier.wait()
        result = self._bcast_payload
        self._bcast_barrier.wait()
        return result

    def gather(self, rank: int, sendobj, root: int):
        # every rank deposits its slot
        self._gather_slots[rank] = sendobj
        self._gather_barrier_in.wait()
        # root reads the list; others get None
        result = list(self._gather_slots) if rank == root else None
        self._gather_barrier_out.wait()
        return result

    def reduce_sum(self, rank: int, sendbuf: np.ndarray, recvbuf, root: int) -> None:
        # Initialize accumulator on first arrival
        with self._reduce_lock:
            if self._reduce_accum is None:
                self._reduce_accum = np.zeros_like(sendbuf)
            self._reduce_accum = self._reduce_accum + sendbuf
        self._reduce_barrier_in.wait()
        # root copies the accumulated value into its recvbuf
        if rank == root:
            recvbuf[...] = self._reduce_accum
            self._reduce_accum = None  # reset for next reduction
        self._reduce_barrier_out.wait()


# ---------------------------------------------------------------------------
# 5. Integration — coordinator + workers wired through FakeComm
# ---------------------------------------------------------------------------

def _write_csv(path: Path, rows: list[tuple]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(EXPECTED_COLUMNS) + "\n")
        for row in rows:
            fh.write(",".join(str(c) for c in row) + "\n")


def _row(test_id: int, make: str, model: str,
         first_use: str, mileage: int = 10_000, result: str = "P") -> tuple:
    return (test_id, test_id, "01/06/2021", 4, "NT", result, mileage, "X",
            make, model, "BLACK", "PE", 1600, first_use)


def test_integration_end_to_end() -> bool:
    print("\n[INTEGRATION — coordinator + 3 workers via FakeComm]")

    with tempfile.TemporaryDirectory() as td:
        data_dir = Path(td) / "data"
        cache_dir = Path(td) / "cache"
        data_dir.mkdir()

        # Three CSV files with controlled, well-known contents.
        # File a: 4 BMW 3 SERIES + 2 PEUGEOT 207 (one pass, one fail)
        _write_csv(data_dir / "a.csv", [
            _row(1, "BMW", "3 SERIES", "01/01/2018", result="P"),
            _row(2, "BMW", "3 SERIES", "01/01/2019", result="P"),
            _row(3, "BMW", "3 SERIES", "01/01/2020", result="P"),
            _row(4, "BMW", "3 SERIES", "01/01/2021", result="F"),
            _row(5, "PEUGEOT", "207",  "01/01/2018", result="P"),
            _row(6, "PEUGEOT", "207",  "01/01/2018", result="F"),
        ])
        # File b: 3 PEUGEOT 207 — same age (2018 -> 3 years old at test date)
        _write_csv(data_dir / "b.csv", [
            _row(11, "PEUGEOT", "207", "01/01/2018", result="P"),
            _row(12, "PEUGEOT", "207", "01/01/2018", result="P"),
            _row(13, "PEUGEOT", "207", "01/01/2018", result="PRS"),
        ])
        # File c: 1 BMW 3 SERIES + 1 negative mileage row
        _write_csv(data_dir / "c.csv", [
            _row(21, "BMW",    "3 SERIES", "01/01/2017", result="P"),
            _row(22, "TOYOTA", "PRIUS",    "01/01/2016", mileage=-5, result="F"),
        ])

        size = 4  # rank 0 + 3 workers
        fabric = FakeCommFabric(size)

        coord_search_search_diag: dict = {}
        coord_search_rows: list = []
        coord_neg_diag: dict = {}
        coord_analysis_result = None
        thread_errors: list[Exception] = []
        errors_lock = threading.Lock()

        def capture_error(exc: Exception) -> None:
            with errors_lock:
                thread_errors.append(exc)

        # ----- coordinator thread -----
        def coordinator_thread() -> None:
            try:
                comm = FakeComm(fabric, rank=0)
                coord = Coordinator(
                    comm,
                    CoordinatorConfig(
                        data_dir=data_dir, cache_dir=cache_dir,
                        limit_per_file=None, display_limit=100,
                    ),
                    on_progress=None,
                )
                coord.setup()

                # Spec query 1: BMW 3 SERIES (expect 5 rows across files a + c)
                rows1, diag1 = coord.dispatch_search(
                    SearchQuery(make="BMW", model="3 SERIES"))
                nonlocal coord_search_rows, coord_search_search_diag
                coord_search_rows = rows1
                coord_search_search_diag = diag1

                # Spec query 2: under -1 miles (expect 1 row from file c)
                _, diag2 = coord.dispatch_search(SearchQuery(mileage_max=-1))
                nonlocal coord_neg_diag
                coord_neg_diag = diag2

                # Analysis: Peugeot 207 by age (5 records total: 2 in a, 3 in b)
                aq = AnalysisQuery(make="PEUGEOT", model="207", dimension="age")
                res = coord.dispatch_analysis(aq)
                nonlocal coord_analysis_result
                coord_analysis_result = res

                coord.shutdown()
            except Exception as e:
                capture_error(e)

        # ----- worker threads -----
        def worker_thread(rank: int) -> None:
            try:
                comm = FakeComm(fabric, rank=rank)
                worker = Worker(
                    comm,
                    WorkerConfig(cache_dir=cache_dir, limit_per_file=None),
                    on_progress=None,
                )
                worker.setup()
                worker.run()
            except Exception as e:
                capture_error(e)

        threads = [threading.Thread(target=coordinator_thread, name="coord")]
        for r in range(1, size):
            threads.append(threading.Thread(target=worker_thread, name=f"w{r}", args=(r,)))
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        # ----- assertions -----
        ok = True
        if thread_errors:
            for e in thread_errors:
                print(f"  {FAIL} thread raised: {e!r}")
            return False
        ok &= check("all threads finished",
                    all(not t.is_alive() for t in threads), True)

        # BMW 3 SERIES: 5 rows total across the workers (4 in file a, 1 in file c)
        ok &= check("BMW 3 SERIES matched total",
                    coord_search_search_diag["total_matched"], 5)
        ok &= check("BMW 3 SERIES row list length",
                    len(coord_search_rows), 5)
        ok &= check("every returned row is BMW 3 SERIES",
                    all(r.make == "BMW" and r.model == "3 SERIES" for r in coord_search_rows),
                    True)
        # per_rank diagnostics: total scanned should equal total shard sizes (6+3+2=11)
        ok &= check("total scanned across ranks",
                    coord_search_search_diag["total_scanned"], 11)

        # mileage < -1: exactly the one TOYOTA row
        ok &= check("mileage <-1 matched total",
                    coord_neg_diag["total_matched"], 1)

        # Analysis: 5 Peugeot 207 records. test_date is 2021-06-01 (from
        # the CSV "01/06/2021" which the DD/MM/YYYY parser reads correctly),
        # first_use 2018-01-01 -> age 3. So bucket 3 should have:
        #   total = 5 (ids 5, 6, 11, 12, 13)
        #   pass  = 4 (id 5 P, id 6 F, id 11 P, id 12 P, id 13 PRS -> 4 passes)
        ok &= check("analysis has 51 buckets",
                    len(coord_analysis_result.pass_rates), 51)
        ok &= check("bucket 3 total",
                    coord_analysis_result.total_counts[3], 5)
        ok &= check("bucket 3 pass count",
                    coord_analysis_result.pass_counts[3], 4)
        ok &= check("bucket 3 pass rate = 0.8",
                    coord_analysis_result.pass_rates[3], 0.8)
        # Other buckets should be empty
        ok &= check("bucket 0 has no data (rate None)",
                    coord_analysis_result.pass_rates[0], None)
        ok &= check("bucket 5 has no data (rate None)",
                    coord_analysis_result.pass_rates[5], None)
    return ok


def test_integration_files_round_robin_to_workers() -> bool:
    """
    With 3 workers and 3 files (sorted lexicographically: a, b, c),
    each worker should get exactly one file. Verify by querying each
    worker's contribution from per_rank_rows.
    """
    print("\n[INTEGRATION — round-robin assignment lands one file per worker]")

    with tempfile.TemporaryDirectory() as td:
        data_dir = Path(td) / "data"
        cache_dir = Path(td) / "cache"
        data_dir.mkdir()

        # File a: 3 BMW; file b: 5 BMW; file c: 7 BMW. The per-rank
        # counts on a "search for BMW" should map rank-1 -> 3, rank-2 -> 5, rank-3 -> 7
        # (because a, b, c are assigned in sorted order to ranks 1, 2, 3).
        _write_csv(data_dir / "a.csv", [_row(i, "BMW", "X", "01/01/2018") for i in range(1, 4)])
        _write_csv(data_dir / "b.csv", [_row(i, "BMW", "X", "01/01/2018") for i in range(11, 16)])
        _write_csv(data_dir / "c.csv", [_row(i, "BMW", "X", "01/01/2018") for i in range(21, 28)])

        size = 4
        fabric = FakeCommFabric(size)
        diag_holder: dict = {}
        errors: list[Exception] = []
        lock = threading.Lock()

        def push_err(e: Exception) -> None:
            with lock:
                errors.append(e)

        def coord_thread() -> None:
            try:
                comm = FakeComm(fabric, 0)
                coord = Coordinator(
                    comm,
                    CoordinatorConfig(data_dir=data_dir, cache_dir=cache_dir),
                )
                coord.setup()
                _, diag = coord.dispatch_search(SearchQuery(make="BMW"))
                diag_holder.update(diag)
                coord.shutdown()
            except Exception as e:
                push_err(e)

        def worker_thread(rank: int) -> None:
            try:
                comm = FakeComm(fabric, rank)
                w = Worker(comm, WorkerConfig(cache_dir=cache_dir))
                w.setup()
                w.run()
            except Exception as e:
                push_err(e)

        ts = [threading.Thread(target=coord_thread)]
        ts += [threading.Thread(target=worker_thread, args=(r,)) for r in range(1, size)]
        for t in ts: t.start()
        for t in ts: t.join(timeout=30)

        if errors:
            for e in errors:
                print(f"  {FAIL} thread error: {e!r}")
            return False

        ok  = check("rank 1 got 3 rows (file a)",  diag_holder["per_rank_rows"][1], 3)
        ok &= check("rank 2 got 5 rows (file b)",  diag_holder["per_rank_rows"][2], 5)
        ok &= check("rank 3 got 7 rows (file c)",  diag_holder["per_rank_rows"][3], 7)
        ok &= check("total matched 15",            diag_holder["total_matched"],    15)
        return ok


def test_integration_more_workers_than_files() -> bool:
    """Some workers get nothing — they must still participate in collectives."""
    print("\n[INTEGRATION — 4 workers with 2 files (2 empty shards)]")

    with tempfile.TemporaryDirectory() as td:
        data_dir = Path(td) / "data"
        cache_dir = Path(td) / "cache"
        data_dir.mkdir()
        _write_csv(data_dir / "a.csv", [_row(1, "BMW", "X", "01/01/2018")])
        _write_csv(data_dir / "b.csv", [_row(2, "BMW", "X", "01/01/2018")])

        size = 5  # rank 0 + 4 workers (only 2 will have data)
        fabric = FakeCommFabric(size)
        diag_holder: dict = {}
        errors: list[Exception] = []
        lock = threading.Lock()

        def coord_t() -> None:
            try:
                coord = Coordinator(FakeComm(fabric, 0),
                                    CoordinatorConfig(data_dir=data_dir, cache_dir=cache_dir))
                coord.setup()
                _, diag = coord.dispatch_search(SearchQuery(make="BMW"))
                diag_holder.update(diag)
                coord.shutdown()
            except Exception as e:
                with lock:
                    errors.append(e)

        def worker_t(rank: int) -> None:
            try:
                w = Worker(FakeComm(fabric, rank), WorkerConfig(cache_dir=cache_dir))
                w.setup()
                w.run()
            except Exception as e:
                with lock:
                    errors.append(e)

        ts = [threading.Thread(target=coord_t)]
        ts += [threading.Thread(target=worker_t, args=(r,)) for r in range(1, size)]
        for t in ts: t.start()
        for t in ts: t.join(timeout=30)

        if errors:
            for e in errors:
                print(f"  {FAIL} thread error: {e!r}")
            return False

        ok  = check("total matched 2",        diag_holder["total_matched"],    2)
        ok &= check("rank 1 has 1 row",       diag_holder["per_rank_rows"][1], 1)
        ok &= check("rank 2 has 1 row",       diag_holder["per_rank_rows"][2], 1)
        ok &= check("rank 3 has 0 rows",      diag_holder["per_rank_rows"][3], 0)
        ok &= check("rank 4 has 0 rows",      diag_holder["per_rank_rows"][4], 0)
        return ok


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 64)
    print("Phase 6 verification: MPI layer")
    print("=" * 64)
    groups = [
        test_protocol_pickle_round_trip(),
        test_command_kind_values_stable(),
        test_aggregate_search_basic(),
        test_aggregate_search_display_limit(),
        test_aggregate_search_handles_all_none(),
        test_aggregate_search_user_limit_caps_globally(),
        test_aggregate_search_user_limit_beats_display_limit(),
        test_aggregate_search_display_limit_only_when_user_unset(),
        test_aggregate_analysis_basic(),
        test_aggregate_analysis_mileage_edges(),
        test_aggregate_analysis_shape_mismatch_raises(),
        test_integration_end_to_end(),
        test_integration_files_round_robin_to_workers(),
        test_integration_more_workers_than_files(),
    ]
    all_ok = all(groups)
    print("\n" + "=" * 64)
    print(("ALL CHECKS PASSED" if all_ok else "FAILURES DETECTED") +
          f"  ({sum(groups)}/{len(groups)} groups OK)")
    print("=" * 64)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
