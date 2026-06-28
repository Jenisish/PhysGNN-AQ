"""Tests for pinball loss and quantile coverage utilities."""

from __future__ import annotations

import pytest
import torch

from src.st_gnn_training import pinball_loss, coverage_and_width


def test_pinball_loss_non_negative():
    pred = torch.randn(50, 3)
    target = torch.randn(50)
    loss = pinball_loss(pred, target)
    assert loss.item() >= 0.0


def test_pinball_loss_at_q50_equals_half_mae():
    """At q=0.50, pinball loss = 0.5 * MAE."""
    pred = torch.randn(100, 1)
    target = torch.randn(100)
    loss = pinball_loss(pred, target, quantiles=[0.50])
    expected = 0.5 * torch.mean(torch.abs(target - pred[:, 0]))
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5)


def test_pinball_loss_gradient_flows():
    pred = torch.randn(20, 3, requires_grad=True)
    target = torch.randn(20)
    loss = pinball_loss(pred, target)
    loss.backward()
    assert pred.grad is not None
    assert not torch.isnan(pred.grad).any()


def test_pinball_loss_shape_mismatch_raises():
    pred = torch.randn(10, 2)
    target = torch.randn(10)
    with pytest.raises(AssertionError):
        pinball_loss(pred, target, quantiles=[0.05, 0.50, 0.95])


def test_coverage_and_width_perfect():
    """When interval covers all points, PICP = 1.0."""
    pred = torch.tensor([[-100.0, 0.0, 100.0]] * 10)
    target = torch.zeros(10)
    picp, mpiw = coverage_and_width(pred, target)
    assert picp == 1.0
    assert mpiw == pytest.approx(200.0)


def test_coverage_and_width_none():
    """When interval covers no points, PICP = 0.0."""
    pred = torch.tensor([[10.0, 15.0, 20.0]] * 10)
    target = torch.full((10,), 100.0)
    picp, mpiw = coverage_and_width(pred, target)
    assert picp == 0.0


def test_pinball_loss_1d_input():
    """Single-column pred should work with 1-quantile list."""
    pred = torch.randn(10, 1)
    target = torch.randn(10)
    loss = pinball_loss(pred, target, quantiles=[0.50])
    assert loss.dim() == 0


def test_pinball_asymmetry():
    """q=0.95 should penalise under-prediction more than over-prediction."""
    target = torch.tensor([10.0])

    # Under-prediction: pred < target
    pred_low = torch.tensor([[5.0]])
    loss_low = pinball_loss(pred_low, target, quantiles=[0.95])

    # Over-prediction: pred > target
    pred_high = torch.tensor([[15.0]])
    loss_high = pinball_loss(pred_high, target, quantiles=[0.95])

    # Under-prediction penalty should be much larger
    assert loss_low.item() > loss_high.item()
