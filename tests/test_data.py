from dataclasses import replace

import numpy as np
import pandas as pd

from src.config import ENGINEERED_COLUMNS
from src.data.loading import TEST, TRAIN, VAL, load_transactions
from src.data.pipeline import prepare_dataset
from src.features.engineering import engineer_features
from src.features.matrices import MISSING_CODE, OTHER_CODE, build_features, drop_duplicate_columns
from src.graph.builder import EDGE_TYPES, build_graph


def test_splits_are_chronological(dataset):
    times = dataset.df["TransactionDT"]
    assert times[dataset.split == TRAIN].max() < times[dataset.split == VAL].min()
    assert times[dataset.split == VAL].max() < times[dataset.split == TEST].min()


def test_sampling_only_thins_non_fraud_training_rows(data_cfg, dataset):
    full, dataset = dataset, prepare_dataset(replace(data_cfg, sample_frac=0.4))
    for split in (VAL, TEST):
        assert (full.split == split).sum() == (dataset.split == split).sum()
    assert full.labels.sum() == dataset.labels.sum()
    assert len(dataset.df) < len(full.df)


def test_features_are_finite(dataset):
    features = dataset.features
    for matrix in (features.numeric, features.dense, features.message, features.codes):
        assert len(matrix) == len(dataset.df)
    assert np.isfinite(features.dense).all() and np.isfinite(features.message).all()
    assert (features.codes.max(axis=0) < features.category_sizes).all()
    assert "V1" in features.numeric_names and "V11" not in features.numeric_names  # a copy


def test_features_do_not_depend_on_later_transactions(data_cfg):
    df = load_transactions(data_cfg)
    everything = engineer_features(df)[ENGINEERED_COLUMNS].head(1000)
    only_past = engineer_features(df.head(1000))[ENGINEERED_COLUMNS]
    pd.testing.assert_frame_equal(everything, only_past)


def test_feature_choices_use_the_training_period_only(data_cfg):
    df = engineer_features(load_transactions(data_cfg))
    is_train = np.arange(len(df)) < 1000
    changed = df.copy()
    changed.loc[~is_train, ["TransactionAmt", "C1", "V1"]] = 1e6
    changed.loc[~is_train, "ProductCD"] = "new"
    first, second = build_features(df, is_train), build_features(changed, is_train)
    assert first.numeric_names == second.numeric_names
    np.testing.assert_array_equal(first.dense[:1000], second.dense[:1000])
    np.testing.assert_array_equal(first.codes[:1000], second.codes[:1000])
    assert (second.codes[1000:, second.category_names.index("ProductCD")] == OTHER_CODE).all()
    assert (first.codes == MISSING_CODE).any()


def test_engineered_values():
    hour = 3600
    df = pd.DataFrame({
        "TransactionID": range(5),
        "TransactionDT": [100 * hour, 101 * hour, 130 * hour, 130 * hour, 400 * hour],
        "TransactionAmt": [10.0, 20.0, 30.0, 5.0, 60.0],
        "card1": [1, 1, 1, 2, 1],
        "addr1": [5.0, 5.0, 5.0, np.nan, 5.0],
        "D1": [4.0, 4.0, 5.0, 0.0, 300.0],
        "P_emaildomain": ["a", "b", "a", None, "a"],
        "DeviceInfo": ["x"] * 5,
    })
    out = engineer_features(df)
    assert out["card_count_1d"].tolist() == [0, 1, 0, 0, 0]
    assert out["card_count_7d"].tolist() == [0, 1, 2, 0, 0]
    np.testing.assert_allclose(out["card_hours_since"], [np.nan, 1, 29, np.nan, 270])
    np.testing.assert_allclose(out["card_amt_ratio"], [np.nan, 2, 2, np.nan, 3])
    np.testing.assert_allclose(out["card_email_share"], [np.nan, 0, 0.5, np.nan, 2 / 3])
    assert np.isnan(out["addr_count_1d"][3])
    # The first three belong to one card holder. The last has the same card1 but another start.
    assert out["client"][0] == out["client"][1] == out["client"][2] != out["client"][4]


def test_near_copies_are_dropped():
    x = pd.DataFrame({"a": [1.0, 2, 3, 4], "b": [2.0, 4, 6, 8], "c": [1.0, 0, 1, 0], "d": 1.0})
    assert drop_duplicate_columns(x) == ["a", "c"]


def test_graph_skips_missing_entities():
    df = pd.DataFrame({
        "TransactionID": [1, 2],
        "client": ["10/300/5", None],
        "card1": [10, 10],
        "addr1": [300.0, np.nan],
        "P_emaildomain": ["gmail.com", None],
        "device": ["Windows", None],
    })
    graph = build_graph(df)
    edges = [
        (EDGE_TYPES[t][0], graph.node_names[s], graph.node_names[d], tx)
        for t, s, d, tx in zip(graph.edge_type, graph.src, graph.dst, graph.edge_tx)
    ]
    assert edges == [
        ("client_transaction", "client_10/300/5", "tx_1", 0),
        ("card_transaction", "card_10", "tx_1", 0),
        ("transaction_address", "tx_1", "addr_300", 0),
        ("card_email", "card_10", "email_gmail.com", 0),
        ("card_device", "card_10", "device_Windows", 0),
        ("email_address", "email_gmail.com", "addr_300", 0),
        ("card_transaction", "card_10", "tx_2", 1),
    ]
    assert graph.edge_ptr.tolist() == [0, 6, 7]
