"""Normalize machine-specific prefixes in validation logs without changing measurements."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]

def normalize_logs():
    for folder in (root / "validation",):
        for path in folder.rglob("*"):
            if path.suffix not in (".log", ".txt", ".stderr"):
                continue
            source = path.read_text()
            normalized = source.replace(str(root), ".").replace(str(Path.home()), "~")
            if normalized != source:
                path.write_text(normalized)

if __name__ == "__main__":
    normalize_logs()
