"""Load the IEEE-CIS transaction files and split them by time."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_COLUMNS, RAW_NUMERIC_COLUMNS, REQUIRED_COLUMNS, V_COLUMNS, DataConfig,
)
from src.features.matrices import drop_duplicate_columns

TRAIN, VAL, TEST = 0, 1, 2


def _useful_v_columns(path: Path, cfg: DataConfig, every: int = 10) -> list[str]:
    """V columns that do not repeat another one, judged on a sample of the training period.

    Deciding this before the full read keeps the memory use low.
    """
    present = [c for c in pd.read_csv(path, nrows=0).columns if c in set(V_COLUMNS)]
    if not present:
        return []
    sample = pd.read_csv(path, usecols=["TransactionDT", *present], dtype=np.float32,
                         skiprows=lambda i: i % every != 0)
    train_end = sample["TransactionDT"].quantile(cfg.train_frac)
    return drop_duplicate_columns(sample.loc[sample["TransactionDT"] <= train_end, present])


def _read(path: Path, v_columns: list[str]) -> pd.DataFrame:
    """Read the columns the project uses, with 32-bit floats to save memory."""
    wanted = {*REQUIRED_COLUMNS, *RAW_NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS, *v_columns}
    present = [c for c in pd.read_csv(path, nrows=0).columns if c in wanted]
    small = {c: "float32" for c in present if c in {*RAW_NUMERIC_COLUMNS, *v_columns}}
    small.pop("TransactionAmt", None)
    return pd.read_csv(path, usecols=present, dtype=small)


def load_transactions(cfg: DataConfig) -> pd.DataFrame:
    """Read both CSV files, merge them and sort the result by time."""
    data_dir = Path(cfg.data_dir)
    transaction_file = data_dir / "train_transaction.csv"
    identity_file = data_dir / "train_identity.csv"
    for path in (transaction_file, identity_file):
        if not path.exists():
            raise SystemExit(
                f"Missing {path}.\n"
                "Download the IEEE-CIS data into data/raw/, or try the project on "
                "synthetic data first:\n"
                "  python main.py sample-data\n"
                "  python main.py train --data-dir data/sample"
            )

    transactions = _read(transaction_file, _useful_v_columns(transaction_file, cfg))
    missing = set(REQUIRED_COLUMNS) - set(transactions.columns)
    if missing:
        raise SystemExit(f"{transaction_file} has no column {', '.join(sorted(missing))}.")
    identity = _read(identity_file, [])
    df = transactions.merge(identity, on="TransactionID", how="left", validate="1:1")
    df = df.sort_values(["TransactionDT", "TransactionID"], ignore_index=True)
    return df.head(cfg.max_rows) if cfg.max_rows else df


def assign_splits(timestamps: pd.Series, cfg: DataConfig) -> np.ndarray:
    """Label each row train, validation or test, in chronological order."""
    train_end = timestamps.quantile(cfg.train_frac)
    val_end = timestamps.quantile(cfg.train_frac + cfg.val_frac)
    return np.select([timestamps <= train_end, timestamps <= val_end], [TRAIN, VAL], TEST)


def keep_after_sampling(df: pd.DataFrame, split: np.ndarray, cfg: DataConfig) -> np.ndarray:
    """Return a mask that thins out non-fraud rows in the training period.

    Validation and test keep every row, so their metrics reflect the real fraud rate.
    """
    rng = np.random.default_rng(cfg.seed)
    drawn = rng.random(len(df)) < cfg.sample_frac
    return (split != TRAIN) | (df["isFraud"].to_numpy() == 1) | drawn
