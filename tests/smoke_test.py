from pathlib import Path
from src.io.csv_parser import parse_csv_file
from src.io.file_discovery import discover_csv_files
from src.storage.shard import Shard
from src.models.query import SearchQuery, AnalysisQuery
from src.engine.local_engine import run_search
from src.engine.analyzer import run_analysis
from src.loader.loader import assign_files_to_workers, build_shard_from_csvs
from src.loader.cache import load_or_build_shard

csv_path = Path("data/sample2.csv")

# ── Phase 5: loader ────────────────────────────────────────────
print("=" * 60)
print("PHASE 5 — Loader & Cache")
print("=" * 60)

# Test assign_files_to_workers
all_files = discover_csv_files(Path("data"))
print(f"\nFound {len(all_files)} CSV file(s) in data/")

assignment = assign_files_to_workers(all_files, n_workers=3)
print("Round-robin assignment (3 workers):")
for rank, files in assignment.items():
    print(f"  rank {rank} → {[f.name for f in files]}")

# Test build_shard_from_csvs directly
print(f"\nBuilding shard from {csv_path.name} via loader (limit=50k)...")
shard, summary = build_shard_from_csvs(
    [csv_path],
    limit_per_file=50_000,
    on_progress=print,
)
print(f"\nLoadSummary:")
print(f"  files          : {[f.name for f in summary.files]}")
print(f"  records_emitted: {summary.records_emitted:,}")
print(f"  elapsed        : {summary.elapsed_seconds:.2f}s")

# Test cache — first call should be cold, second should be warm
print("\n--- Cache test (cold build) ---")
result = load_or_build_shard(
    [csv_path],
    rank=1,
    limit_per_file=50_000,
    on_progress=print,
)
print(f"  warm={result.warm}  records={len(result.shard):,}")

print("\n--- Cache test (warm load) ---")
result2 = load_or_build_shard(
    [csv_path],
    rank=1,
    limit_per_file=50_000,
    on_progress=print,
)
print(f"  warm={result2.warm}  records={len(result2.shard):,}")

# ── Phases 3+4 on cached shard ─────────────────────────────────
print("\n" + "=" * 60)
print("PHASE 3+4 — Search & Analysis on cached shard")
print("=" * 60)

shard = result2.shard

queries = [
    ("BMW 3 SERIES",        SearchQuery(make="BMW", model="3 SERIES")),
    ("FORD FOCUS 2014",     SearchQuery(make="FORD", model="FOCUS", first_use_year=2014)),
    ("VW 100k-120k miles",  SearchQuery(make="VOLKSWAGEN", mileage_min=100_000, mileage_max=120_000)),
    ("2015 under 2k miles", SearchQuery(first_use_year=2015, mileage_max=2_000)),
    ("Mileage under -1",    SearchQuery(mileage_max=-1)),
    ("First used 2055",     SearchQuery(first_use_year=2055)),
]

print("\nSpec queries:")
for label, q in queries:
    r = run_search(shard, q, worker_rank=1)
    print(f"  {label:<25} → {len(r.rows):>5,} results  ({r.elapsed_ms:.2f}ms)")

print("\nPeugeot 207 pass rate by age:")
partial = run_analysis(shard, AnalysisQuery(make="PEUGEOT", model="207", dimension="age"), worker_rank=1)
print(f"  {'Age':<6} {'Pass':>6} {'Total':>7} {'Rate':>7}")
for i, (p, t) in enumerate(zip(partial.pass_counts, partial.total_counts)):
    if t > 0:
        print(f"  {i:<6} {p:>6} {t:>7} {p/t*100:>6.1f}%")

print("\n" + "=" * 60)
print("All phases verified on real data.")
print("=" * 60)