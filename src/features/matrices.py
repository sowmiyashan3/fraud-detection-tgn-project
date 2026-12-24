"""Turn the feature table into the arrays that the two models read.

All choices that depend on the data (columns to drop, category codes, scaling) are made on
the training period only.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_COLUMNS, ENGINEERED_COLUMNS, MESSAGE_COLUMNS, RAW_NUMERIC_COLUMNS, V_COLUMNS,
)

CLIP = 10.0
MAX_CATEGORIES = 100
FIT_ROWS = 50_000
MISSING_CODE, OTHER_CODE = 0, 1  # known values start at 2


@dataclass
class FeatureSet:
    numeric: np.ndarray         # raw values with NaN where missing, for the trees
    dense: np.ndarray           # scaled values and missing-value flags, for the TGN (16-bit)
    message: np.ndarray         # scaled MESSAGE_COLUMNS, stored in the graph memory
    codes: np.ndarray           # category codes: 0 missing, 1 other, 2 and up a known value
    category_sizes: list[int]
    numeric_names: list[str]
    category_names: list[str]

    def select(self, keep: np.ndarray) -> "FeatureSet":
        """The same features for the rows in ``keep``."""
        return FeatureSet(self.numeric[keep], self.dense[keep], self.message[keep],
                          self.codes[keep], self.category_sizes, self.numeric_names,
                          self.category_names)


def _spread(rows: np.ndarray, limit: int) -> np.ndarray:
    """At most ``limit`` rows, evenly spread over the period."""
    return rows[np.linspace(0, len(rows) - 1, min(limit, len(rows))).astype(int)]


def drop_duplicate_columns(x: pd.DataFrame, threshold: float = 0.95) -> list[str]:
    """Columns to keep so that no two are nearly copies of each other.

    Most of the 339 V columns repeat others, and dropping those saves memory and time.
    """
    x = x.fillna(-1)
    x = x.loc[:, x.std() > 0]
    corr = np.abs(np.corrcoef(x.to_numpy("float64"), rowvar=False)).reshape(x.shape[1], -1)
    kept: list[int] = []
    for i in range(x.shape[1]):
        if not kept or corr[i, kept].max() < threshold:
            kept.append(i)
    return [x.columns[i] for i in kept]


def _scale(values: np.ndarray, fit_rows: np.ndarray) -> np.ndarray:
    """Compress long tails with a signed log, then center, scale and clip. Missing becomes 0."""
    x = np.sign(values) * np.log1p(np.abs(values))
    known = x[fit_rows][~np.isnan(x[fit_rows])]
    low, middle, high = np.percentile(known, [25, 50, 75]) if len(known) else (0.0, 0.0, 0.0)
    return np.nan_to_num(np.clip((x - middle) / ((high - low) or 1.0), -CLIP, CLIP))


def _encode(values: pd.Series, fit_rows: np.ndarray) -> tuple[np.ndarray, int]:
    text = values.astype("string")
    known = text.iloc[fit_rows].value_counts().index[:MAX_CATEGORIES]
    codes = pd.Index(known).get_indexer(text) + OTHER_CODE + 1  # unknown values come back as -1, so they get OTHER_CODE
    return np.where(text.isna(), MISSING_CODE, codes), len(known) + 2


def build_features(df: pd.DataFrame, is_train: np.ndarray) -> FeatureSet:
    train_rows = np.flatnonzero(is_train)
    fit_rows = _spread(train_rows, FIT_ROWS)

    v_columns = [c for c in V_COLUMNS if c in df]
    names = [c for c in RAW_NUMERIC_COLUMNS if c in df] + ENGINEERED_COLUMNS + v_columns
    numeric = np.empty((len(df), len(names)), dtype="float32")
    for i, name in enumerate(names):
        numeric[:, i] = df[name].to_numpy()
    numeric[~np.isfinite(numeric)] = np.nan

    dense = np.empty_like(numeric)
    for i in range(len(names)):
        dense[:, i] = _scale(numeric[:, i], fit_rows)
    message = dense[:, [names.index(c) for c in MESSAGE_COLUMNS if c in names]]

    # Columns are often missing together, so one flag per distinct pattern is enough.
    _, patterns = np.unique(np.isnan(numeric[fit_rows]), axis=1, return_index=True)
    flags = np.isnan(numeric[:, np.sort(patterns)]).astype("float16")

    category_names = [c for c in CATEGORICAL_COLUMNS if c in df]
    encoded = [_encode(df[c], train_rows) for c in category_names]
    return FeatureSet(
        numeric=numeric,
        dense=np.hstack([dense.astype("float16"), flags]),
        message=message.astype("float32"),
        codes=np.stack([codes for codes, _ in encoded], axis=1).astype("int16"),
        category_sizes=[size for _, size in encoded],
        numeric_names=names,
        category_names=category_names,
    )
