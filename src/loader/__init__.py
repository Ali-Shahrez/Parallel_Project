"""Loader layer — CSV-to-Shard build pipeline + cache management."""

from .loader import (
    assign_files_to_workers,
    build_shard_from_csvs,
    LoadSummary,
)
from .cache import (
    load_or_build_shard,
    compute_cache_key,
    CacheResult,
    shard_pickle_path,
    shard_key_path,
    DEFAULT_CACHE_DIR,
    CACHE_SCHEMA_VERSION,
)

__all__ = [
    "assign_files_to_workers",
    "build_shard_from_csvs",
    "LoadSummary",
    "load_or_build_shard",
    "compute_cache_key",
    "CacheResult",
    "shard_pickle_path",
    "shard_key_path",
    "DEFAULT_CACHE_DIR",
    "CACHE_SCHEMA_VERSION",
]
