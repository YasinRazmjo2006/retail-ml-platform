"""Verify that the raw dataset exists; guide the user otherwise."""

import sys
from pathlib import Path

RAW_DIR = Path("data/raw")
RAW_FILE = RAW_DIR / "Online Retail.xlsx"
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_FILE.exists():
        size_mb = RAW_FILE.stat().st_size / (1024 * 1024)
        print(f"[OK] Found {RAW_FILE} ({size_mb:.1f} MB)")
        return 0
    print(f"[ERROR] Dataset not found at {RAW_FILE}")
    print()
    print("Download it manually:")
    print(f"  {URL}")
    print(f"  Then place it in: {RAW_FILE.resolve()}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
