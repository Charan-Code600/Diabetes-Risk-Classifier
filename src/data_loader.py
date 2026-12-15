

import pandas as pd

from src.config import DATA_FILE, EXPECTED_COLUMNS


def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_FILE}")
    return pd.read_csv(DATA_FILE)


def check_columns(data):
    missing = [name for name in EXPECTED_COLUMNS if name not in data.columns]
    extra = [name for name in data.columns if name not in EXPECTED_COLUMNS]
    if missing or extra:
        raise ValueError(f"Column mismatch. Missing: {missing}, extra: {extra}")
    print(f"All {len(EXPECTED_COLUMNS)} expected columns found.")

