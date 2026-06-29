"""Tests for PhysGNNAQ model, physics loss and training utilities."""

from __future__ import annotations

import pytest
import torch
from torch_geometric.data import Data

from src.physgnnaq import PhysGNNAQ
from src.st_gnn_training import physics_loss
from src.st_gnn_training import train_epoch, eval_epoch, gaussian_nll


def _make_synthetic_snapshot(n_nodes: int = 5, n_features: int = 4, seed: int = 0) -> Data:
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(n_nodes, n_features, generator=rng)
    y = torch.rand(n_nodes, generator=rng) * 100
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
    edge_weight = torch.rand(edge_index.shape[1], generator=rng)
    train_mask = torch.tensor([True, True, True, False, False])
    test_mask = torch.tensor([False, False, False, True, True])
    return Data(
        x=x,
        y=y,
        edge_index=edge_index,
        edge_weight=edge_weight,
        train_mask=train_mask,
        test_mask=test_mask,
    )


def test_physgnn_none_output_shape():
    model = PhysGNNAQ(
        in_channels=4, hidden_channels=8, gru_hidden=8,
        temporal_window=1, num_layers=2, dropout=0.1,
        uncertainty="none", conv_type="sage",
    )
    data = _make_synthetic_snapshot()
    out = model(data.x, data.edge_index, data.edge_weight)
    assert out.shape == (data.num_nodes, 1)


def test_physgnn_gaussian_output_shape():
    model = PhysGNNAQ(
        in_channels=4, hidden_channels=8, gru_hidden=8,
        temporal_window=1, num_layers=2, dropout=0.1,
        uncertainty="gaussian", conv_type="sage",
    )
    data = _make_synthetic_snapshot()
    out = model(data.x, data.edge_index, data.edge_weight)
    assert out.shape == (data.num_nodes, 2)


def test_gat_convs_are_configured_to_use_edge_weights():
    model = PhysGNNAQ(
        in_channels=4, hidden_channels=8, gru_hidden=8,
        temporal_window=1, num_layers=2, dropout=0.1,
        uncertainty="none", conv_type="gat", gat_heads=1,
    )
    assert all(getattr(conv, "lin_edge", None) is not None for conv in model.convs)


def test_physgnn_skip_input_output_shape():
    model = PhysGNNAQ(
        in_channels=4,
        hidden_channels=8,
        gru_hidden=8,
        temporal_window=1,
        num_layers=2,
        dropout=0.1,
        uncertainty="none",
        conv_type="sage",
        skip_input=True,
    )
    data = _make_synthetic_snapshot()
    out = model(data.x, data.edge_index, data.edge_weight)
    assert out.shape == (data.num_nodes, 1)


def test_physics_loss_components_non_negative():
    data = _make_synthetic_snapshot()
    pred = torch.rand(data.num_nodes, 2)
    loss, components = physics_loss(pred, data.edge_index, data.edge_weight)
    assert loss.item() >= 0.0
    assert components["spatial"] >= 0.0
    assert components["temporal"] == 0.0  # no prev_pred provided
    assert components["total"] >= 0.0


def test_physics_loss_with_temporal():
    data = _make_synthetic_snapshot()
    pred = torch.rand(data.num_nodes, 2)
    prev = torch.rand(data.num_nodes, 2)
    loss, components = physics_loss(pred, data.edge_index, data.edge_weight, prev_pred=prev)
    assert components["temporal"] > 0.0
    assert components["total"] == pytest.approx(components["spatial"] + components["temporal"], rel=1e-5)


def test_physics_loss_temporal_callback_lifecycle():
    """Temporal term should be zero when prev_pred is None, positive when provided, and use correct column."""
    data = _make_synthetic_snapshot()
    pred = torch.rand(data.num_nodes, 2)

    # Phase 1: no prev_pred -> temporal should be exactly 0
    loss1, comp1 = physics_loss(pred, data.edge_index, data.edge_weight)
    assert comp1["temporal"] == 0.0

    # Phase 2: provide prev_pred -> temporal should be > 0
    prev = torch.rand(data.num_nodes, 2)
    loss2, comp2 = physics_loss(pred, data.edge_index, data.edge_weight, prev_pred=prev)
    assert comp2["temporal"] > 0.0
    assert comp2["total"] == pytest.approx(comp2["spatial"] + comp2["temporal"], rel=1e-5)

    # Phase 3: 1D prev_pred should also work
    prev_1d = torch.rand(data.num_nodes)
    loss3, comp3 = physics_loss(pred, data.edge_index, data.edge_weight, prev_pred=prev_1d)
    assert comp3["temporal"] > 0.0

    # Phase 4: quantile-shaped prev_pred [q05, q50, q95] -> uses q50 (column 1)
    pred_q = torch.rand(data.num_nodes, 3)
    prev_q = torch.rand(data.num_nodes, 3)
    loss4, comp4 = physics_loss(pred_q, data.edge_index, data.edge_weight, prev_pred=prev_q)
    assert comp4["temporal"] > 0.0
    explicit_temporal = ((pred_q[:, 1] - prev_q[:, 1]) ** 2).mean().item()
    assert comp4["temporal"] == pytest.approx(explicit_temporal, rel=1e-5)

    # Phase 5: zero alpha_temporal should suppress temporal even with prev_pred
    loss5, comp5 = physics_loss(pred, data.edge_index, data.edge_weight, prev_pred=prev, alpha_temporal=0.0)
    assert comp5["temporal"] > 0.0  # component still reported
    assert comp5["total"] == pytest.approx(comp5["spatial"], rel=1e-5)

    # Phase 6: zero alpha_spatial should suppress spatial
    loss6, comp6 = physics_loss(pred, data.edge_index, data.edge_weight, prev_pred=prev, alpha_spatial=0.0)
    assert comp6["total"] == pytest.approx(comp6["temporal"], rel=1e-5)

    # Phase 7: zero edges -> spatial should be 0, temporal still works
    empty_edge = torch.empty(2, 0, dtype=torch.long)
    loss7, comp7 = physics_loss(pred, empty_edge, None, prev_pred=prev)
    assert comp7["spatial"] == 0.0
    assert comp7["temporal"] > 0.0


def test_physics_loss_aod_consistency_on_unlabeled_nodes():
    """AOD-consistency loss is computed on unlabeled nodes and excludes train nodes."""
    n_nodes = 5
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
    pred = torch.rand(n_nodes, 3, requires_grad=True)
    aod = torch.rand(n_nodes)
    rh = torch.rand(n_nodes) * 100
    blh = torch.rand(n_nodes) * 500
    train_mask = torch.tensor([True, True, False, False, False])

    loss, comp = physics_loss(
        pred,
        edge_index,
        alpha_spatial=0.0,
        alpha_temporal=0.0,
        alpha_aod=1.0,
        aod=aod,
        rh=rh,
        blh=blh,
        train_mask=train_mask,
    )
    assert comp["aod"] >= 0.0
    loss.backward()
    # Gradients through train nodes must be zero because the AOD loss is masked.
    assert pred.grad is not None
    assert torch.allclose(pred.grad[train_mask], torch.zeros_like(pred.grad[train_mask]))


def test_physics_loss_aod_consistency_requires_inputs():
    """AOD-consistency raises if required tensors are missing."""
    n_nodes = 4
    edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    pred = torch.rand(n_nodes, 3)
    train_mask = torch.tensor([True, False, False, False])

    with pytest.raises(ValueError):
        physics_loss(pred, edge_index, alpha_aod=1.0, train_mask=train_mask)


def test_physics_loss_wind_direction():
    """Wind-direction loss penalises gradients that contradict wind alignment."""
    n_nodes = 3
    # Edge 0 -> 2 with strong wind alignment (wind at 2 blows from 0).
    edge_index = torch.tensor([[0], [2]], dtype=torch.long)
    pred = torch.tensor([[1.0, 5.0, 9.0], [1.0, 4.0, 8.0], [1.0, 2.0, 6.0]])
    wind_align = torch.tensor([1.0])

    loss, comp = physics_loss(pred, edge_index, alpha_wind=1.0, wind_align=wind_align)
    assert comp["wind"] > 0.0
    # If the gradient follows the wind (pred[2] >= pred[0]), penalty is zero.
    pred_ok = torch.tensor([[1.0, 2.0, 3.0], [1.0, 4.0, 8.0], [1.0, 5.0, 9.0]])
    _, comp_ok = physics_loss(pred_ok, edge_index, alpha_wind=1.0, wind_align=wind_align)
    assert comp_ok["wind"] == 0.0


def test_gaussian_nll_shape():
    pred = torch.randn(10, 2)
    target = torch.randn(10)
    loss = gaussian_nll(pred, target)
    assert loss.dim() == 0
    assert loss.item() >= -10.0  # rough sanity bound


def test_train_and_eval_epoch_run():
    device = torch.device("cpu")
    loader = [_make_synthetic_snapshot(seed=i) for i in range(3)]
    model = PhysGNNAQ(
        in_channels=4, hidden_channels=8, gru_hidden=8,
        temporal_window=1, num_layers=2, dropout=0.1,
        uncertainty="gaussian", conv_type="sage",
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    train_metrics = train_epoch(model, loader, optimizer, device, uncertainty="gaussian")
    assert "loss" in train_metrics
    assert not torch.isnan(torch.tensor(train_metrics["loss"]))

    eval_metrics = eval_epoch(model, loader, device, uncertainty="gaussian")
    assert "train" in eval_metrics and "test" in eval_metrics
    assert "r2" in eval_metrics["test"]


def test_train_and_eval_epoch_none_uncertainty():
    device = torch.device("cpu")
    loader = [_make_synthetic_snapshot(seed=i) for i in range(3)]
    model = PhysGNNAQ(
        in_channels=4, hidden_channels=8, gru_hidden=8,
        temporal_window=1, num_layers=2, dropout=0.1,
        uncertainty="none", conv_type="sage",
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    train_metrics = train_epoch(model, loader, optimizer, device, uncertainty="none")
    assert "loss" in train_metrics
    assert not torch.isnan(torch.tensor(train_metrics["loss"]))

    eval_metrics = eval_epoch(model, loader, device, uncertainty="none")
    assert "train" in eval_metrics and "test" in eval_metrics
    assert "r2" in eval_metrics["test"]
    assert "nll" in eval_metrics["test"]
    assert eval_metrics["test"]["nll"] is None or torch.isnan(torch.tensor(eval_metrics["test"]["nll"]))


# ── PhysGNNAQ-specific tests ──────────────────────────────────────────────


def test_physgnn_quantile_output_shape():
    model = PhysGNNAQ(
        in_channels=4, hidden_channels=8, gru_hidden=8,
        temporal_window=7, num_layers=2, dropout=0.1,
        uncertainty="quantile", conv_type="sage",
    )
    data = _make_synthetic_snapshot()
    out = model(data.x, data.edge_index, data.edge_weight)
    assert out.shape == (data.num_nodes, 3)


def test_physgnn_quantile_monotonicity():
    """Softplus-delta guarantees q05 ≤ q50 ≤ q95 for any input."""
    model = PhysGNNAQ(
        in_channels=4, hidden_channels=16, gru_hidden=16,
        temporal_window=1, num_layers=2, dropout=0.0,
        uncertainty="quantile", conv_type="sage",
    )
    model.eval()
    for seed in range(100):
        data = _make_synthetic_snapshot(seed=seed)
        with torch.no_grad():
            out = model(data.x, data.edge_index, data.edge_weight)
        q05, q50, q95 = out[:, 0], out[:, 1], out[:, 2]
        assert (q50 >= q05).all(), f"q50 < q05 at seed {seed}"
        assert (q95 >= q50).all(), f"q95 < q50 at seed {seed}"


def test_physgnn_gat_ablation():
    """GAT conv_type should also work."""
    model = PhysGNNAQ(
        in_channels=4, hidden_channels=8, gru_hidden=8,
        temporal_window=1, num_layers=2, dropout=0.1,
        uncertainty="quantile", conv_type="gat", gat_heads=1,
    )
    data = _make_synthetic_snapshot()
    out = model(data.x, data.edge_index, data.edge_weight)
    assert out.shape == (data.num_nodes, 3)


def test_physgnn_temporal_input():
    """Model should accept [N, T, F] inputs from temporal windowing."""
    model = PhysGNNAQ(
        in_channels=4, hidden_channels=8, gru_hidden=8,
        temporal_window=7, num_layers=2, dropout=0.1,
        uncertainty="quantile", conv_type="sage",
    )
    data = _make_synthetic_snapshot()
    # Simulate temporal window: [N, T=7, F]
    x_temporal = data.x.unsqueeze(1).expand(-1, 7, -1)
    out = model(x_temporal, data.edge_index, data.edge_weight)
    assert out.shape == (data.num_nodes, 3)


def test_physgnn_train_quantile():
    """Training loop should work with PhysGNNAQ in quantile mode."""
    device = torch.device("cpu")
    loader = [_make_synthetic_snapshot(seed=i) for i in range(3)]
    model = PhysGNNAQ(
        in_channels=4, hidden_channels=8, gru_hidden=8,
        temporal_window=1, num_layers=2, dropout=0.1,
        uncertainty="quantile", conv_type="sage",
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    metrics = train_epoch(model, loader, optimizer, device, uncertainty="quantile")
    assert "loss" in metrics
    assert not torch.isnan(torch.tensor(metrics["loss"]))

    eval_metrics = eval_epoch(model, loader, device, uncertainty="quantile")
    assert "test" in eval_metrics
    assert "coverage_90" in eval_metrics["test"]

