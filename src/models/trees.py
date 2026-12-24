"""Gradient-boosted trees on the transaction features, and their combination with the TGN.

Trees are strong on wide tables with many missing values. The TGN adds what it learned from
the sequence of linked transactions.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from src.config import TreeConfig
from src.features.matrices import FeatureSet


def _table(features: FeatureSet, start: int, end: int) -> np.ndarray:
    return np.hstack([features.numeric[start:end], features.codes[start:end]]).astype("float32")


def train_trees(features: FeatureSet, labels: np.ndarray, n_train: int, val_end: int,
                cfg: TreeConfig) -> HistGradientBoostingClassifier:
    """Fit on the training period, and stop when the validation loss stops improving."""
    n_numeric = features.numeric.shape[1]
    categorical = np.arange(n_numeric, n_numeric + features.codes.shape[1])
    model = HistGradientBoostingClassifier(
        learning_rate=cfg.learning_rate, max_iter=cfg.max_iter,
        max_leaf_nodes=cfg.max_leaf_nodes, min_samples_leaf=cfg.min_samples_leaf,
        l2_regularization=cfg.l2_regularization, max_features=cfg.max_features,
        categorical_features=categorical, early_stopping=True,
        n_iter_no_change=cfg.patience, random_state=cfg.seed,
    )
    return model.fit(
        _table(features, 0, n_train), labels[:n_train],
        X_val=_table(features, n_train, val_end), y_val=labels[n_train:val_end],
    )


def score_trees(model, features: FeatureSet, start: int, end: int) -> np.ndarray:
    return model.predict_proba(_table(features, start, end))[:, 1]


def _logits(*scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.stack(scores, axis=1).astype("float64"), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def combine(val_scores: list[np.ndarray], val_labels: np.ndarray,
            scores: list[np.ndarray]) -> np.ndarray:
    """Weigh the models by how well they did on the validation period, and apply that."""
    weights = LogisticRegression().fit(_logits(*val_scores), val_labels)
    return weights.predict_proba(_logits(*scores))[:, 1]
