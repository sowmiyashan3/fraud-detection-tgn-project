"""Project settings: columns, hyperparameters, paths and service credentials."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
SAMPLE_DATA_DIR = PROJECT_ROOT / "data" / "sample"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

load_dotenv(PROJECT_ROOT / ".env")

# Columns the project cannot run without. All others are used when the files contain them.
REQUIRED_COLUMNS = [
    "TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1", "P_emaildomain",
    "D1", "isFraud",
]
V_COLUMNS = [f"V{i}" for i in range(1, 340)]
RAW_NUMERIC_COLUMNS = [
    "TransactionAmt", "card2", "card3", "card5", "addr1", "addr2", "dist1", "dist2",
    *[f"C{i}" for i in range(1, 15)],
    *[f"D{i}" for i in range(1, 16)],
    *[f"id_{i:02d}" for i in (*range(1, 12), 13, 14, *range(17, 23), 24, 25, 26, 32)],
]
CATEGORICAL_COLUMNS = [
    "ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
    *[f"M{i}" for i in range(1, 10)],
    "DeviceType", "DeviceInfo",
    *[f"id_{i}" for i in (12, 15, 16, 23, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38)],
]

# Built in src/features/engineering.py from the transaction and earlier ones.
ENGINEERED_COLUMNS = [
    "amt_decimal", "hour", "day_of_week",
    *[f"{key}_{name}" for key in ("client", "card", "addr", "email", "device")
      for name in ("count_1d", "count_7d", "hours_since")],
    "client_count",
    *[f"{key}_{name}" for key in ("client", "card") for name in ("amt_ratio", "amt_zscore")],
    "card_email_share", "card_device_share", "client_device_share",
]

# Stored with every graph interaction, so this set stays small.
MESSAGE_COLUMNS = [
    "TransactionAmt", *ENGINEERED_COLUMNS,
    *[f"C{i}" for i in range(1, 15)], *[f"D{i}" for i in range(1, 6)],
]


@dataclass
class DataConfig:
    """How the transactions are loaded and split."""

    data_dir: str = str(RAW_DATA_DIR)
    sample_frac: float = 1.0  # share of non-fraud rows kept, in the training period only
    train_frac: float = 0.70
    val_frac: float = 0.15    # the remaining 15% is the test period
    max_rows: int | None = None
    seed: int = 42


@dataclass
class ModelConfig:
    memory_dim: int = 100
    time_dim: int = 100
    embedding_dim: int = 100
    num_neighbors: int = 10
    dropout: float = 0.3
    category_dim: int = 8


@dataclass
class TrainConfig:
    epochs: int = 10
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 3
    focal_alpha: float = 0.75  # weight of the fraud class
    focal_gamma: float = 2.0
    seed: int = 42


@dataclass
class TreeConfig:
    learning_rate: float = 0.05
    max_iter: int = 1000        # an upper limit; early stopping picks the real number
    max_leaf_nodes: int = 63
    min_samples_leaf: int = 50
    l2_regularization: float = 5.0
    max_features: float = 0.3   # share of columns tried at each split
    patience: int = 50
    seed: int = 42


def get_setting(name: str, default: str | None = None) -> str:
    """Read a setting from the environment or .env, or explain how to set it."""
    value = os.environ.get(name) or default
    if not value:
        raise SystemExit(
            f"{name} is not set. Copy .env.example to .env and fill it in."
        )
    return value
