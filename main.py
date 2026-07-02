"""
Top-level entry point.

Launch with::

    mpiexec -n 4 python main.py --limit-per-file 100000

Rank 0 becomes the coordinator and opens the CLI; ranks 1..N become
workers that load their assigned shard and serve queries.

Architecture
------------
* This file does NOT do CSV parsing, shard math, or query logic. It
  only does three things:

    1. parse command-line flags,
    2. dispatch to either the coordinator or a worker based on MPI rank,
    3. tear down cleanly on exit.

* The CLI itself (Phase 7) imports the ``Coordinator`` class and drives
  it. This file is small on purpose — easier to read, easier to swap
  out (e.g. for a GUI launcher that bypasses the CLI).

Why we import mpi4py *inside* ``main()``
-----------------------------------------
The import has a real cost: loading the MPI shared library, initializing
the runtime, performing a barrier across all ranks. We want any
``--help`` flag or ``main.py`` syntax error to surface *before* we pay
that cost. Putting the import inside ``main`` gives us cheap failures
on misuse.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_arg_parser() -> argparse.ArgumentParser:
    """
    Define the command-line surface.

    Kept as a separate function so unit tests can introspect / drive it.
    """
    p = argparse.ArgumentParser(
        prog="mot-distributed",
        description=(
            "Distributed MOT test-data browser. "
            "Launch with mpiexec; rank 0 hosts the CLI, ranks 1..N serve shards."
        ),
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing the DfT MOT CSV files. "
             "Defaults to <project_root>/data.",
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory for cached shards. Defaults to <project_root>/cache.",
    )
    p.add_argument(
        "--limit-per-file",
        type=int,
        default=None,
        metavar="N",
        help="Cap each CSV file at N input rows (dev mode). "
             "Use 100000 for the spec's test runs. Omit for full ingestion.",
    )
    p.add_argument(
        "--display-limit",
        type=int,
        default=200,
        metavar="N",
        help="Maximum number of search-result rows shown by the CLI per query "
             "(default: 200). Does not affect analysis queries.",
    )
    p.add_argument(
        "--screenshots-dir",
        type=Path,
        default=None,
        help="Directory to save analysis charts to. Defaults to "
             "<project_root>/screenshots.",
    )
    p.add_argument(
        "--show-charts",
        action="store_true",
        help="Open analysis charts in an interactive matplotlib window in "
             "addition to saving them. Requires a display; default off. "
             "Ignored when --gui is set (the GUI embeds charts directly).",
    )
    p.add_argument(
        "--gui",
        action="store_true",
        help="Launch the Tkinter GUI on rank 0 instead of the text REPL. "
             "Workers behave identically. Requires a display.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    """
    Entry point. Returns a process exit code.

    The dispatch is the only non-obvious thing here: we read the rank
    out of the MPI communicator and branch — rank 0 runs the
    coordinator + CLI, all others run the worker loop. Both paths
    eventually return; the MPI runtime tears down on process exit.
    """
    args = build_arg_parser().parse_args(argv)

    # Lazy MPI import: keeps argparse failures from paying MPI startup cost.
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if size < 2:
        if rank == 0:
            print(
                "[error] need at least 2 MPI ranks (1 coordinator + 1 worker). "
                "Launch with: mpiexec -n 2 python main.py [...]",
                file=sys.stderr,
            )
        return 2

    # Per-rank progress sink — stdout, prefixed with rank for legibility.
    # The coordinator's CLI will replace this later with a quieter sink
    # once it owns the screen; for the load phase, verbose is the goal.
    def stamp(msg: str) -> None:
        print(f"[rank {rank}] {msg}", flush=True)

    if rank == 0:
        # Lazy import keeps the worker process from compiling the CLI module
        # (which depends on matplotlib, etc.).
        from src.io import project_root
        from src.mpi import Coordinator, CoordinatorConfig

        config = CoordinatorConfig(
            data_dir=args.data_dir,
            cache_dir=args.cache_dir,
            limit_per_file=args.limit_per_file,
            display_limit=args.display_limit,
        )
        coord = Coordinator(comm, config, on_progress=stamp)
        screenshots_dir = args.screenshots_dir or (project_root() / "screenshots")

        try:
            coord.setup()
            if args.gui:
                # GUI is imported only when needed — it pulls in Tk,
                # which we don't want on cluster nodes that have no
                # display.
                from src.ui import GuiConfig, run_gui
                run_gui(
                    coord,
                    GuiConfig(screenshots_dir=screenshots_dir),
                )
            else:
                from src.ui import CliConfig, run_cli
                run_cli(
                    coord,
                    CliConfig(
                        screenshots_dir=screenshots_dir,
                        show_charts=args.show_charts,
                    ),
                )
        finally:
            coord.shutdown()
        return 0

    # All non-zero ranks: worker
    from src.mpi import Worker, WorkerConfig
    worker = Worker(
        comm,
        WorkerConfig(cache_dir=args.cache_dir, limit_per_file=args.limit_per_file),
        on_progress=stamp,
    )
    worker.setup()
    worker.run()
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    raise SystemExit(main())
