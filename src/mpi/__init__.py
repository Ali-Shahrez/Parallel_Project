"""MPI layer — coordinator, worker, and on-wire message protocol."""

from .protocol import Command, CommandKind, LoadAssignment
from .coordinator import (
    Coordinator,
    CoordinatorConfig,
    aggregate_search,
    aggregate_analysis,
)
from .worker import Worker, WorkerConfig

__all__ = [
    "Command",
    "CommandKind",
    "LoadAssignment",
    "Coordinator",
    "CoordinatorConfig",
    "aggregate_search",
    "aggregate_analysis",
    "Worker",
    "WorkerConfig",
]
