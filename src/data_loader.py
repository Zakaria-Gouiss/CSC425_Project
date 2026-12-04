#basic data loading 
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "dataset.csv"


def load_dataset() -> pd.DataFrame: #arrow function that loads our dataset from path, using pathlib to import it
    """Load the Spotify tracks dataset."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATASET_PATH}" 
        )

    return pd.read_csv(DATASET_PATH)
