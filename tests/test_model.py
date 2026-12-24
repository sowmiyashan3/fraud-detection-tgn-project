import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from src.config import ModelConfig, TrainConfig, TreeConfig
from src.models.memory import NodeMemory
from src.models.losses import FocalLoss
from src.models.tgn import FraudTGN
from src.models.trees import combine
from src.training.metrics import fraud_metrics
from src.training.trainer import evaluate, load_checkpoint, score_range, train, train_epoch


def test_focal_loss_matches_cross_entropy_when_gamma_is_zero():
    logits, targets = torch.tensor([0.3, -1.2]), torch.tensor([1.0, 0.0])
    expected = 0.5 * F.binary_cross_entropy_with_logits(logits, targets)
    assert torch.isclose(FocalLoss(alpha=0.5, gamma=0)(logits, targets), expected)


def test_metrics_for_a_perfect_ranking():
    metrics = fraud_metrics(np.array([0, 0, 0, 1]), np.array([0.1, 0.2, 0.3, 0.9]))
    assert metrics["pr_auc"] == metrics["recall_at_1pct_fpr"] == metrics["ks"] == 1.0


def test_training_updates_every_part_of_the_model(dataset):
    torch.manual_seed(0)
    model = FraudTGN(dataset, ModelConfig())
    before = model.trained_weights()
    labels = torch.tensor(dataset.labels, dtype=torch.float32)
    train_epoch(model, labels, 1024, torch.optim.Adam(model.parameters()), FocalLoss(), 256)
    after = model.trained_weights()
    for part in ("memory.gru", "memory.time_enc", "embedding.conv", "classifier.attention",
                 "classifier.categories"):
        assert any(not torch.equal(before[k], after[k]) for k in before if k.startswith(part)), part


def test_scores_do_not_depend_on_later_transactions(dataset):
    """Changing the features of transactions 600+ must not change the scores before them."""
    changed = copy.deepcopy(dataset)
    for matrix in (changed.features.dense, changed.features.message):
        matrix[600:] = 5.0
    scores = []
    for data in (dataset, changed):
        torch.manual_seed(0)
        model = FraudTGN(data, ModelConfig())
        model.eval()
        model.reset()
        scores.append(score_range(model, 0, 800, 200))
    np.testing.assert_allclose(scores[0][:600], scores[1][:600])
    assert not np.allclose(scores[0][600:], scores[1][600:])


def test_history_changes_the_score(dataset):
    """The same transactions score differently once the graph has seen earlier ones."""
    torch.manual_seed(0)
    model = FraudTGN(dataset, ModelConfig())
    model.eval()
    model.reset()
    cold = model.score(1000, 1100)
    model.observe(0, 1000)
    assert not torch.allclose(cold, model.score(1000, 1100))


def test_memory_keeps_the_latest_interaction_of_each_node():
    src, dst = torch.tensor([0, 0, 1]), torch.tensor([1, 2, 2])
    times = torch.tensor([10, 20, 30])
    memory = NodeMemory(4, 1, 8, 8, src, dst, lambda e: times[e], lambda e: e.view(-1, 1).float())
    memory.observe(torch.tensor([0, 1]))
    assert memory.pending.tolist() == [1, 0, 1, -1]
    state, last_update = memory(torch.arange(4))
    assert last_update.tolist() == [20, 10, 20, 0]
    assert state[3].abs().sum() == 0 and (state[:3].abs().sum(dim=1) > 0).all()

    memory.observe(torch.tensor([2]))
    assert memory.pending.tolist() == [1, 2, 2, -1]
    torch.testing.assert_close(memory.state[1:3], state[1:3])  # applied once the nodes returned
    assert memory.state[0].abs().sum() == 0                    # still pending


def test_trees_are_reused_and_can_run_alone(dataset, data_cfg, tmp_path, capsys):
    settings = (data_cfg, ModelConfig(), TrainConfig(epochs=1), tmp_path, "cpu")
    first = train(dataset, *settings, TreeConfig(max_iter=5), trees_only=True)
    assert "Reusing" not in capsys.readouterr().out
    assert train(dataset, *settings, TreeConfig(max_iter=5), trees_only=True) == first
    assert "Reusing" in capsys.readouterr().out
    train(dataset, *settings, TreeConfig(max_iter=6), trees_only=True)
    assert "Reusing" not in capsys.readouterr().out


def test_combining_ignores_a_useless_model():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 2000)
    good, noise = np.clip(0.3 + 0.4 * labels + rng.normal(0, 0.2, 2000), 0, 1), rng.random(2000)
    combined = combine([good, noise], labels, [good, noise])
    alone = fraud_metrics(labels, good)["pr_auc"]
    assert fraud_metrics(labels, combined)["pr_auc"] > alone - 0.01


def test_model_from_an_earlier_version_is_refused(tmp_path):
    torch.save({"weights": {}}, tmp_path / "model.pt")
    with pytest.raises(SystemExit, match="train"):
        load_checkpoint(tmp_path)


def test_saved_model_reproduces_its_metrics(dataset, data_cfg, tmp_path):
    first = train(dataset, data_cfg, ModelConfig(), TrainConfig(epochs=1), tmp_path, "cpu",
                  TreeConfig(max_iter=20))
    second = evaluate(dataset, tmp_path, "cpu")
    assert first == pytest.approx(second)
    saved = pd.read_csv(tmp_path / "predictions.csv")
    assert {"fraud_score", "tgn_only_score", "trees_only_score"} <= set(saved)
    assert json.loads((tmp_path / "metrics.json").read_text())["test"]["combined"] == second
