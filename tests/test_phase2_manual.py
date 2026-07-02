from src.io.file_discovery import discover_csv_files
from src.io.csv_parser import parse_csv_file

def test_file_discovery():
    files = discover_csv_files()
    print("Found files:", files)
    assert isinstance(files, list)

def test_csv_parsing():
    files = discover_csv_files()

    for f in files[:1]:  # test only 1 file first
        records = list(parse_csv_file(f, limit=1000))
        print("Parsed records:", len(records))
        assert len(records) > 0