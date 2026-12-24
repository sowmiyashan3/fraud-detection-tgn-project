"""Run loading, feature engineering and graph building as one step."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import DataConfig
from src.data.loading import TEST, TRAIN, assign_splits, keep_after_sampling, load_transactions
from src.features.engineering import engineer_features
from src.features.matrices import FeatureSet, build_features
from src.graph.builder import TemporalGraph, build_graph

# What the graph, the predictions and the reports need once the feature arrays exist.
_REPORT_COLUMNS = ["TransactionID", "TransactionDT", "TransactionAmt", "client", "card1", "addr1",
                   "P_emaildomain", "device", "hour", "card_count", "card_hours_since", "isFraud"]


@dataclass
class Dataset:
    df: pd.DataFrame      # one row per transaction, sorted by time
    features: FeatureSet  # same rows as df
    split: np.ndarray     # TRAIN, VAL or TEST for each row
    graph: TemporalGraph
    history: pd.DataFrame  # every transaction before the test period, before any sampling

    @property
    def labels(self) -> np.ndarray:
        return self.df["isFraud"].to_numpy()


def prepare_dataset(cfg: DataConfig) -> Dataset:
    """Build the dataset. The same config always gives the same result."""
    print(f"Loading transactions from {cfg.data_dir} ...")
    df = engineer_features(load_transactions(cfg))
    split = assign_splits(df["TransactionDT"], cfg)
    features = build_features(df, is_train=split == TRAIN)
    df = df[_REPORT_COLUMNS].copy()
    history = df[split != TEST]

    # Sampling comes last, so counts and other features still see every transaction.
    keep = keep_after_sampling(df, split, cfg)
    if not keep.all():
        df, split, features = df[keep].reset_index(drop=True), split[keep], features.select(keep)

    graph = build_graph(df)
    print(
        f"{len(df):,} transactions ({df['isFraud'].mean():.2%} fraud), "
        f"{len(features.numeric_names) + len(features.category_names)} features, "
        f"{graph.num_nodes:,} nodes, {graph.num_edges:,} edges"
    )
    return Dataset(df, features, split, graph, history)
