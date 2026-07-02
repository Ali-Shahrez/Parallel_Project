# Data Visualization for MOT Database

A distributed Python application for browsing and analyzing the UK
Department for Transport's MOT test-results dataset using MPI
(Message Passing Interface).

The user runs queries on a coordinator process (rank 0); the dataset is
partitioned across one or more worker processes (ranks 1..N), each
holding its slice of the data in memory. Search queries are broadcast,
filtered locally on each worker, and gathered back to the coordinator
for display. Pass-rate analyses are reduced as numpy histograms and
rendered as matplotlib line charts.

The project was developed as the COMP 410 (Parallel and Distributed
Computing) semester project at FAST-NUCES, Spring 2026.

---

## Features

- **Two front ends sharing one coordinator.** A text REPL (default) and
  a Tkinter GUI (launched with `--gui`).
- **Distributed search.** Filter by make, model, first-use year, and/or
  mileage range. Results from every worker are merged and capped to the
  user's `limit=N`.
- **Pass-rate analysis.** By vehicle age (in years) or by mileage (in
  10,000-mile buckets). Workers contribute partial histograms; the
  coordinator reduces with `MPI.SUM` and divides element-wise to produce
  pass rates.
- **Persistent shard cache.** Each worker pickles its built shard to
  `cache/shard_<rank>.pkl.gz` with a sidecar JSON fingerprint. Warm
  startup is roughly 10–50× faster than a cold rebuild from CSV.
- **131 verification groups across 8 phases**, all passing. Includes an
  in-process FakeComm test harness that exercises the full MPI workflow
  without a running `mpirun`.

---

## Requirements

- Python 3.10 or newer (uses PEP 604 union syntax, `match`/`case`-free
  but typed throughout)
- An MPI implementation. OpenMPI and MPICH both work; `mpiexec` must
  be on the `PATH`.
- For the GUI: a working Tk install (`python3-tk` on Debian/Ubuntu) and
  a display server (`$DISPLAY` set).

Python packages are listed in `requirements.txt` and can be installed
with:

```bash
pip install -r requirements.txt
```

Or directly:

```bash
pip install mpi4py numpy matplotlib
```

`mpi4py` will compile against your installed MPI; make sure the MPI
runtime is on the path before installing (`mpicc --version` should
work).

---

## Data placement

Download the **MOT Testing Data Results (2021)** zip from the DfT
website and extract the CSVs into a `data/` directory at the project
root:

```
mot-distributed/
├── data/
│   ├── dft_test_result_2021_01.csv
│   ├── dft_test_result_2021_02.csv
│   ├── ...
│   └── dft_test_result_2021_12.csv
├── src/
├── tests/
└── main.py
```

The discovery layer scans `./data/` relative to the project root and
filters out failure-item files automatically (the spec requires only
the test-result files). Different data directories can be supplied via
`--data-dir`.

---

## Running the application

### Quick start (one machine, four ranks)

```bash
mpiexec -n 4 python main.py --limit-per-file 100000
```

This launches the coordinator (rank 0) and three workers (ranks 1–3).
The `--limit-per-file 100000` flag matches the spec's dev-mode wording
("you may pick 1 lac entries from each file") and keeps cold startup
brisk. Omit it to ingest entire files.

On startup you will see per-rank load output:

```
[rank 1] WORKER rank=1 assigned 4 file(s)
[rank 1] START dft_test_result_2021_01.csv
[rank 1]   dft_test_result_2021_01.csv: read=1000 emitted=1000 skipped=0
...
[rank 0] COORD waiting for workers to finish loading...
[rank 0] COORD all workers ready

mot>
```

### CLI commands

```
search [make=X] [model=Y] [year=YYYY] [mileage=LO..HI] [limit=N]
analyze make=X model=Y by=age|mileage
stats
help
quit
```

Example session covering all six required spec queries plus the three
required analyses:

```text
mot> search make=BMW model="3 SERIES"
mot> search make=FORD model=FOCUS year=2014
mot> search make=VOLKSWAGEN mileage=100000..120000
mot> search year=2015 mileage=..2000
mot> search mileage=..-1
mot> search year=2055
mot> analyze make=PEUGEOT model=207 by=age
mot> analyze make=KIA model=RIO by=age
mot> analyze make=FERRARI model=458 by=mileage
mot> quit
```

Notes on the grammar:

- `make` and `model` are normalized to uppercase, with whitespace
  collapsed. `make=bmw model="3 series"` works.
- `mileage` accepts `LO..HI`, `..HI`, `LO..`, a single int (treated as
  upper bound — "under N"), or negative values (the spec's `..-1`
  query).
- `limit` defaults to 20. The user-set limit caps the **merged**
  result across all workers, not per worker. Without a limit, the
  global safety cap is 200 rows (configurable with `--display-limit`).

### Launching the GUI

```bash
mpiexec -n 4 python main.py --limit-per-file 100000 --gui
```

A Tkinter window opens on rank 0 with two tabs:

- **Search** — six filter fields (Make, Model, First-use year,
  Mileage min, Mileage max, Limit) plus Search/Clear buttons. Results
  appear in a scrollable table; the first row is auto-selected and
  expanded to a full 14-field detail panel below.
- **Analysis** — Make/Model fields plus a By age / By mileage radio.
  The Analyze button renders a matplotlib chart inline in the window.

A status bar at the bottom of either tab reports per-query timing and
match counts. Closing the window broadcasts SHUTDOWN to all workers
and exits cleanly.

### Cluster execution

To run across multiple machines, supply a hostfile to `mpiexec`:

```bash
mpiexec -n 4 -hostfile hosts.txt python main.py --limit-per-file 100000
```

`hosts.txt` lists one hostname per line (the format is implementation-
specific; OpenMPI accepts `hostname slots=N`). The data directory must
exist at the same relative path on every node, or be on a shared
filesystem.

---

## Command-line flags

| Flag | Default | Purpose |
|---|---|---|
| `--data-dir PATH` | `./data` | Directory containing the DfT CSV files. |
| `--cache-dir PATH` | `./cache` | Directory for per-worker pickled shards. |
| `--limit-per-file N` | unset (full file) | Cap per-file ingestion at N rows. Use 100000 for the spec's dev runs. |
| `--display-limit N` | 200 | Safety cap on CLI search results when the user has not set a per-query `limit=`. |
| `--screenshots-dir PATH` | `./screenshots` | Directory for analysis chart PNGs. |
| `--show-charts` | off | (CLI only) Also display each chart in an interactive matplotlib window. Ignored when `--gui` is set. |
| `--gui` | off | Launch the Tkinter GUI on rank 0 instead of the REPL. |

---

## Reproducing the required screenshots

After launching the application with at least the spec's 100k-per-file
dev limit:

1. **BMW 3 SERIES** — `search make=BMW model="3 SERIES"`
2. **Ford Focus first used 2014** — `search make=FORD model=FOCUS year=2014`
3. **Volkswagen, 100k–120k miles** — `search make=VOLKSWAGEN mileage=100000..120000`
4. **First used 2015, under 2k miles** — `search year=2015 mileage=..2000`
5. **Negative mileage** — `search mileage=..-1`
6. **First used 2055** — `search year=2055`
7. **Peugeot 207 by age** — `analyze make=PEUGEOT model=207 by=age`
8. **Kia Rio by age** — `analyze make=KIA model=RIO by=age`
9. **Ferrari 458 by mileage** — `analyze make=FERRARI model=458 by=mileage`

Search results are visible in the terminal (or GUI table). Analysis
charts are saved to `screenshots/` automatically with deterministic
filenames (`peugeot_207_by_age.png`, etc.); pass `--show-charts` to
also display them interactively in the CLI mode.

---

## Layout

```
mot-distributed/
├── main.py                 # MPI entry point; argparse + rank dispatch
├── src/
│   ├── models/             # TestRecord, Vehicle, queries, results
│   ├── utils/              # Normalization (text, dates, ints)
│   ├── io/                 # CSV parser, file discovery
│   ├── storage/            # Shard class, indices, bisect helpers
│   ├── engine/             # Local search engine, pass-rate analyzer
│   ├── loader/             # Builder, cache manager
│   ├── mpi/                # Coordinator, Worker, on-wire protocol
│   └── ui/                 # CLI REPL, Tkinter GUI, matplotlib viz
├── tests/                  # Per-phase verification suites
├── report/                 # Project report (.docx)
├── data/                   # Source CSVs (gitignored; user-supplied)
├── cache/                  # Pickled shards (gitignored; auto-built)
└── screenshots/            # Generated analysis charts (gitignored)
```

---

## Running the tests

Each phase has its own self-contained test runner:

```bash
python3 -m tests.test_phase1   # models + normalization
python3 -m tests.test_phase2   # CSV parser
python3 -m tests.test_phase3   # shard + indices
python3 -m tests.test_phase4   # engine + analyzer
python3 -m tests.test_phase5   # loader + cache
python3 -m tests.test_phase6   # MPI layer (in-process FakeComm harness)
python3 -m tests.test_phase7   # CLI + visualizer
xvfb-run -a python3 -m tests.test_phase11   # GUI (requires display or xvfb)
```

The GUI test prefers a real `$DISPLAY` and falls back to `xvfb-run`
when invoked headless. All 131 verification groups should pass.

The Phase 6 suite drives the live coordinator and worker classes
end-to-end via a threaded in-process `FakeComm`, so MPI bugs surface in
CI without needing a running `mpirun`.

---

## Known limitations

- Cache invalidation is keyed on file mtime and size, not content hash.
  An mtime-preserving copy that changes file contents will not
  invalidate the cache. Workaround: `touch` the file or delete the
  cache directory.
- The MPI comm cannot multiplex queries. The GUI enforces this with a
  busy-flag that disables the action buttons during a dispatch; the
  CLI is naturally serial.
- The application does not implement fault tolerance. If a worker
  dies, the next collective will hang. Recovery is out of scope for
  the project.

---

## License

Coursework project, not for redistribution. The MOT dataset itself is
public, published by the UK Department for Transport under the Open
Government Licence v3.0.
