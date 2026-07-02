"""Engine layer — local search and analysis primitives (no MPI)."""

from .local_engine import run_search
from .analyzer import run_analysis

__all__ = ["run_search", "run_analysis"]
