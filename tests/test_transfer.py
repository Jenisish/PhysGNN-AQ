"""Tests for transfer learning: zero-shot and few-shot evaluation."""

from __future__ import annotations

import torch
from torch_geometric.data import Data

from src.physgnnaq import PhysGNNAQ
from src.transfer import few_shot_transfer, zero_shot_transfer


def _make_loader(n_nodes: int = 6, n_features: int = 4, n_days: int = 3):
    loader = []
    for _ in range(n_days):
        x = torch.randn(n_nodes, n_features)
        y = torch.randn(n_nodes).abs() * 50 + 10
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
        edge_weight = torch.ones(4)
        train_mask = torch.tensor([True, True, True, False, False, False])
        val_mask = torch.tensor([False, False, False, True, True, False])
        test_mask = torch.tensor([False, False, False, False, False, True])
        data = Data(
            x=x, y=y, edge_index=edge_index, edge_weight=edge_weight,
            train_mask=train_mask, val_mask=val_mask, test_mask=test_mask,
            num_nodes=n_nodes,
        )
        loader.append(data)
    return loader


def _make_model(n_features: int = 4):
    return PhysGNNAQ(
        in_channels=n_features, hidden_channels=16, gru_hidden=16,
        num_layers=1, dropout=0.1, uncertainty="quantile", conv_type="sage",
    )


def test_zero_shot_returns_metrics_dict():
    model = _make_model()
    loader = _make_loader()
    device = torch.device("cpu")

    metrics = zero_shot_transfer(model, loader, device, uncertainty="quantile")
    assert isinstance(metrics, dict)
    # Should contain at least some metric
    assert len(metrics) > 0


def test_few_shot_k1_uses_one_station():
    """Few-shot with k=1 should fine-tune and return metrics."""
    model = _make_model()
    train_loader = _make_loader()
    eval_loader = _make_loader()
    device = torch.device("cpu")

    metrics = few_shot_transfer(
        model, train_loader, eval_loader, device,
        k=1, max_epochs=3, patience=2, uncertainty="quantile",
    )
    assert metrics["k"] == 1.0
    assert "n_finetune_epochs" in metrics
    assert metrics["n_finetune_epochs"] >= 1


def test_few_shot_does_not_mutate_source_model():
    """Few-shot should deep-copy the model, not modify the source."""
    model = _make_model()
    device = torch.device("cpu")

    # Save original weights.
    original_state = {k: v.clone() for k, v in model.state_dict().items()}

    train_loader = _make_loader()
    eval_loader = _make_loader()

    few_shot_transfer(
        model, train_loader, eval_loader, device,
        k=1, max_epochs=3, patience=2, uncertainty="quantile",
    )

    # Source model weights should be unchanged.
    for name, param in model.state_dict().items():
        assert torch.allclose(param, original_state[name]), (
            f"Source model param {name} was mutated by few_shot_transfer"
        )
