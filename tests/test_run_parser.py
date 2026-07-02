from pathlib import Path
from src.io.csv_parser import parse_csv_file

file_path = Path("data/sample.csv")

for i, record in enumerate(parse_csv_file(file_path, limit=10)):
    print(record)

print("DONE")