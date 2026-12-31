"""Baixa o dataset Telco Customer Churn para data/raw/."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import download_raw_data  # noqa: E402


def main() -> None:
    path = download_raw_data()
    print(f"Dataset disponível em: {path}")


if __name__ == "__main__":
    main()
