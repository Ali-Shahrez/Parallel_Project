"""I/O layer — CSV parsing and file discovery."""

from .csv_parser import (
    parse_csv_file,
    CsvSchemaError,
    EXPECTED_COLUMNS,
    N_COLUMNS,
)
from .file_discovery import (
    discover_csv_files,
    DEFAULT_DATA_DIR,
    project_root,
)

__all__ = [
    "parse_csv_file",
    "CsvSchemaError",
    "EXPECTED_COLUMNS",
    "N_COLUMNS",
    "discover_csv_files",
    "DEFAULT_DATA_DIR",
    "project_root",
]
