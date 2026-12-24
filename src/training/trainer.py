"""Train both models, evaluate them on the test period and save the results."""
import json
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.config import DataConfig, ModelConfig, TrainConfig, TreeConfig
from src.data.loading import TEST, TRAIN, VAL
from src.data.pipeline import Dataset, prepare_dataset
from src.models.losses import FocalLoss
from src.models.tgn import FraudTGN
from src.models.trees import combine, score_trees, train_trees
from src.training.metrics import fraud_metrics

CHECKPOINT = "model.pt"
TREES = "trees.joblib"
FORMAT = 3  # raised when saved models stop matching the code
METRICS = "metrics.json"
PREDICTIONS = "predictions.csv"


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _batches(start: int, end: int, size: int):
    return ((i, min(i + size, end)) for i in range(start, end, size))


def train_epoch(model, labels, n_train, optimizer, loss_fn, batch_size) -> float:
    """One pass over the training period, starting from an empty memory."""
    model.train()
    model.reset()
    total = 0.0
    batches = list(_batches(0, n_train, batch_size))
    for start, end in tqdm(batches, desc="  training", leave=False):
        optimizer.zero_grad()
        loss = loss_fn(model.score(start, end), labels[start:end])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model.observe(start, end)
        total += loss.item() * (end - start)
    return total / n_train


@torch.no_grad()
def score_range(model, start: int, end: int, batch_size: int) -> np.ndarray:
    """Score transactions in order, adding each batch to the memory after scoring it."""
    model.eval()
    scores = []
    for a, b in tqdm(list(_batches(start, end, batch_size)), desc="  scoring", leave=False):
        scores.append(torch.sigmoid(model.score(a, b)).cpu().numpy())
        model.observe(a, b)
    return np.concatenate(scores)


@torch.no_grad()
def replay(model, end: int, batch_size: int) -> None:
    """Rebuild the memory from the first ``end`` transactions."""
    model.eval()
    model.reset()
    for a, b in tqdm(list(_batches(0, end, batch_size)), desc="  replaying", leave=False):
        model.observe(a, b)


def split_ends(data: Dataset) -> tuple[int, int, int]:
    n_train = int((data.split == TRAIN).sum())
    n_val = int((data.split == VAL).sum())
    n_test = int((data.split == TEST).sum())
    return n_train, n_train + n_val, n_train + n_val + n_test


def _get_trees(data: Dataset, data_cfg: DataConfig, cfg: TreeConfig, output_dir: Path,
               n_train: int, val_end: int):
    """Load the trees of an earlier run on exactly the same data and settings, or train them."""
    x = data.features
    made_from = {
        "format": FORMAT, "data": asdict(data_cfg), "settings": asdict(cfg),
        "columns": x.numeric_names + x.category_names, "shape": x.numeric.shape,
        "check": float(np.nansum(x.numeric[::100], dtype="float64")),
    }
    path = output_dir / TREES
    if path.exists():
        saved = joblib.load(path)
        if isinstance(saved, dict) and saved["made_from"] == made_from:
            print(f"Reusing the boosted trees in {path}")
            return saved["model"]
    print("Training the boosted trees ...")
    model = train_trees(x, data.labels, n_train, val_end, cfg)
    joblib.dump({"model": model, "made_from": made_from}, path)
    return model


def _save_checkpoint(output_dir: Path, weights: dict | None, data: Dataset, data_cfg: DataConfig,
                     model_cfg: ModelConfig, batch_size: int, history: list[dict]) -> None:
    torch.save({
        "format": FORMAT,
        "weights": weights,  # None when only the trees were trained
        "data_config": asdict(data_cfg),
        "model_config": asdict(model_cfg),
        "batch_size": batch_size,
        "num_transactions": len(data.df),
        "history": history,
    }, output_dir / CHECKPOINT)


def train(data: Dataset, data_cfg: DataConfig, model_cfg: ModelConfig, cfg: TrainConfig,
          output_dir, device: str | None = None, tree_cfg: TreeConfig = TreeConfig(),
          trees_only: bool = False) -> dict:
    """Train the trees and the TGN, both with early stopping, then evaluate them together."""
    torch.manual_seed(cfg.seed)
    device = device or pick_device()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    n_train, val_end, _ = split_ends(data)

    trees = _get_trees(data, data_cfg, tree_cfg, output_dir, n_train, val_end)
    val = fraud_metrics(data.labels[n_train:val_end],
                        score_trees(trees, data.features, n_train, val_end))
    print(f"{trees.n_iter_} trees | val PR-AUC {val['pr_auc']:.4f} | "
          f"val ROC-AUC {val['roc_auc']:.4f}")

    if trees_only:
        _save_checkpoint(output_dir, None, data, data_cfg, model_cfg, cfg.batch_size, [])
        return evaluate(data, output_dir, device)

    model = FraudTGN(data, model_cfg, device)
    labels = torch.tensor(data.labels, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    # Smaller steps in later epochs keep the training from jumping away from a good solution.
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.epochs, cfg.lr / 20)
    loss_fn = FocalLoss(cfg.focal_alpha, cfg.focal_gamma)

    print(f"Training the TGN on {device} for up to {cfg.epochs} epochs ...")
    best, history, stale = -1.0, [], 0
    for epoch in range(1, cfg.epochs + 1):
        loss = train_epoch(model, labels, n_train, optimizer, loss_fn, cfg.batch_size)
        schedule.step()
        # The memory carries over, so validation sees the full training history.
        val = fraud_metrics(data.labels[n_train:val_end],
                            score_range(model, n_train, val_end, cfg.batch_size))
        history.append({"epoch": epoch, "train_loss": loss, **val})
        print(f"Epoch {epoch:02d} | loss {loss:.4f} | val PR-AUC {val['pr_auc']:.4f} | "
              f"val ROC-AUC {val['roc_auc']:.4f}")
        if val["pr_auc"] > best:
            best, stale = val["pr_auc"], 0
            # Saved right away, so a run that is stopped can still be used with `evaluate`.
            _save_checkpoint(output_dir, model.trained_weights(), data, data_cfg, model_cfg,
                             cfg.batch_size, history)
        else:
            stale += 1
            if stale >= cfg.patience:
                print(f"No improvement for {cfg.patience} epochs, stopping.")
                break

    return evaluate(data, output_dir, device)


def load_checkpoint(output_dir) -> dict:
    path = Path(output_dir) / CHECKPOINT
    if not path.exists():
        raise SystemExit(f"No trained model at {path}. Run `python main.py train` first.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != FORMAT:
        raise SystemExit(
            f"{path} was saved by an earlier version of this project. "
            "Run `python main.py train` again."
        )
    return checkpoint


def check_same_data(checkpoint: dict, data: Dataset) -> None:
    if checkpoint["num_transactions"] != len(data.df):
        raise SystemExit("The data has changed since training. Train the model again.")


def load_trained_dataset(output_dir) -> tuple[Dataset, DataConfig]:
    """Rebuild the dataset that the saved model was trained on."""
    checkpoint = load_checkpoint(output_dir)
    cfg = DataConfig(**checkpoint["data_config"])
    data = prepare_dataset(cfg)
    check_same_data(checkpoint, data)
    return data, cfg


def load_predictions(output_dir) -> pd.DataFrame:
    return pd.read_csv(Path(output_dir) / PREDICTIONS)


def evaluate(data: Dataset, output_dir, device: str | None = None) -> dict:
    """Score the test period with the saved models and write metrics and predictions."""
    output_dir = Path(output_dir)
    checkpoint = load_checkpoint(output_dir)
    check_same_data(checkpoint, data)

    n_train, val_end, end = split_ends(data)
    trees = joblib.load(output_dir / TREES)["model"]
    scores = {"trees_only": score_trees(trees, data.features, n_train, end)}
    if checkpoint["weights"] is not None:
        model = FraudTGN(data, ModelConfig(**checkpoint["model_config"]), device or pick_device())
        model.load_trained_weights(checkpoint["weights"])
        batch_size = checkpoint["batch_size"]
        replay(model, n_train, batch_size)
        scores["tgn_only"] = score_range(model, n_train, end, batch_size)

    # The weights of the two models come from the validation period, never from the test period.
    n_val = val_end - n_train
    val_labels, test_labels = data.labels[n_train:val_end], data.labels[val_end:end]
    test_scores = {name: s[n_val:] for name, s in scores.items()}
    if len(scores) > 1:
        combined = combine([s[:n_val] for s in scores.values()], val_labels,
                           list(test_scores.values()))
        test_scores = {"combined": combined, **test_scores}
    results = {name: fraud_metrics(test_labels, s) for name, s in test_scores.items()}
    final = next(iter(results))
    (output_dir / METRICS).write_text(json.dumps({
        "data_dir": checkpoint["data_config"]["data_dir"],
        "final_model": final,
        "test": results,
        "validation": {name: fraud_metrics(val_labels, s[:n_val]) for name, s in scores.items()},
        "tgn_history": checkpoint["history"],
    }, indent=2))

    columns = ["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1",
               "P_emaildomain", "device", "isFraud"]
    predictions = data.df.loc[val_end:end - 1, columns].assign(
        fraud_score=test_scores[final],
        **{f"{name}_score": s for name, s in test_scores.items() if name != final})
    predictions.sort_values("fraud_score", ascending=False).to_csv(
        output_dir / PREDICTIONS, index=False
    )

    print("\nTest period results")
    titles = {"combined": "Combined", "trees_only": "Trees only", "tgn_only": "TGN only"}
    print(" " * 18 + "".join(f"{titles[name]:>12}" for name in results))
    for label, key in (("PR-AUC", "pr_auc"), ("ROC-AUC", "roc_auc"),
                       ("Recall @ 1% FPR", "recall_at_1pct_fpr"), ("KS statistic", "ks")):
        print(f"  {label:<16}" + "".join(f"{r[key]:>12.4f}" for r in results.values()))
    print(f"  Random guessing would give a PR-AUC of {results[final]['fraud_rate']:.4f}.")
    print(f"\nSaved {CHECKPOINT}, {TREES}, {METRICS} and {PREDICTIONS} to {output_dir}")
    return results[final]
