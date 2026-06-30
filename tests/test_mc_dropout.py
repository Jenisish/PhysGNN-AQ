"""Tests for MC Dropout epistemic uncertainty estimation."""

from __future__ import annotations

import torch
from torch_geometric.data import Data

from src.mc_dropout import mc_dropout_predict
from src.physgnnaq import PhysGNNAQ


def _make_data(n_nodes: int = 6, n_features: int = 4):
    return Data(
        x=torch.randn(n_nodes, n_features),
        edge_index=torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long),
        edge_weight=torch.ones(4),
        num_nodes=n_nodes,
    )


def _make_model(n_features: int = 4, dropout: float = 0.3):
    return PhysGNNAQ(
        in_channels=n_features, hidden_channels=16, gru_hidden=16,
        num_layers=1, dropout=dropout, uncertainty="quantile", conv_type="sage",
    )


def test_mc_dropout_returns_expected_keys():
    model = _make_model()
    data = _make_data()
    result = mc_dropout_predict(model, data, n_passes=5)

    assert "mean" in result
    assert "std" in result
    assert "all_passes" in result
    assert "q05" in result
    assert "q50" in result
    assert "q95" in result
    assert result["all_passes"].shape == (5, 6)
    assert result["mean"].shape == (6,)
    assert result["std"].shape == (6,)


def test_mc_dropout_std_nonzero_with_dropout():
    """With dropout > 0, predictions should vary across passes."""
    model = _make_model(dropout=0.5)
    data = _make_data()
    result = mc_dropout_predict(model, data, n_passes=20)

    # With high dropout, at least some nodes should have non-zero std.
    assert result["std"].sum() > 0


def test_mc_dropout_std_zero_without_dropout():
    """With dropout=0, all passes should be identical."""
    model = _make_model(dropout=0.0)
    data = _make_data()
    result = mc_dropout_predict(model, data, n_passes=10)

    # All passes identical → std should be ~0.
    assert result["std"].max() < 1e-5


def test_mc_dropout_restores_model_state():
    """After MC dropout, model.training should be restored to its original value."""
    model = _make_model()
    data = _make_data()

    # Test with model initially in eval mode.
    model.eval()
    assert not model.training
    mc_dropout_predict(model, data, n_passes=3)
    assert not model.training

    # Test with model initially in train mode.
    model.train()
    assert model.training
    mc_dropout_predict(model, data, n_passes=3)
    assert model.training
