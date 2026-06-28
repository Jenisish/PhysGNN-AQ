from __future__ import annotations
import torch
from pathlib import Path
import numpy as np
from sklearn.metrics import r2_score
from src.constants import load_constants

"""Physics-informed regularisation losses for ST-GNN predictions."""




def physics_loss(
    pred: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor | None = None,
    alpha_spatial: float = 1.0,
    alpha_temporal: float = 1.0,
    prev_pred: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute physics-informed regularisation losses.

    The implemented loss has two smoothness terms:

    * Spatial smoothness: ``MSE(pred[src] - pred[dst])`` over graph edges,
      weighted by ``edge_weight`` when provided.
    * Temporal smoothness: ``MSE(pred[t] - pred[t-1])`` across consecutive
      daily snapshots.

    Parameters
    ----------
    pred:
        Predictions of shape ``[n_nodes, ...]``.  For Gaussian outputs the
        first channel (``pred[:, 0]``) is treated as the mean prediction.
    edge_index:
        Edge index of shape ``[2, n_edges]``.
    edge_weight:
        Optional edge weights of shape ``[n_edges]``.  Defaults to uniform
        weights.
    alpha_spatial:
        Weight for the spatial smoothness term.
    alpha_temporal:
        Weight for the temporal smoothness term.
    prev_pred:
        Optional predictions from the previous daily snapshot.  Must have the
        same node ordering as ``pred``.

    Returns
    -------
    loss:
        Scalar regularisation loss.
    components:
        Dictionary with ``spatial``, ``temporal`` and ``total`` values.
    """
    if pred.dim() > 1:
        if pred.shape[1] == 3:
            # Quantile output [q05, q50, q95]: use q50 as point prediction.
            pred_value = pred[:, 1]
        else:
            # Gaussian [mean, log_var] or other: use first column.
            pred_value = pred[:, 0]
    else:
        pred_value = pred

    n_edges = edge_index.shape[1]
    device = pred.device

    spatial = torch.tensor(0.0, device=device)
    if n_edges > 0:
        src, dst = edge_index[0], edge_index[1]
        diff = pred_value[src] - pred_value[dst]
        sq_diff = diff ** 2
        if edge_weight is not None:
            sq_diff = sq_diff * edge_weight
        spatial = sq_diff.mean()

    temporal = torch.tensor(0.0, device=device)
    if prev_pred is not None:
        if prev_pred.dim() > 1:
            prev_value = prev_pred[:, 0]
        else:
            prev_value = prev_pred
        temporal = ((pred_value - prev_value) ** 2).mean()

    total = alpha_spatial * spatial + alpha_temporal * temporal
    components = {
        "spatial": float(spatial.item()),
        "temporal": float(temporal.item()),
        "total": float(total.item()),
    }
    return total, components

"""Pinball (quantile) loss for uncertainty-aware PM2.5 prediction."""




def pinball_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    quantiles: list[float] | tuple[float, ...] = (0.05, 0.50, 0.95),
) -> torch.Tensor:
    """Compute the pinball loss across multiple quantiles.

    For quantile *q*, under-prediction is penalised by *q* and
    over-prediction by *(1 − q)*.  At q = 0.95, missing high is punished
    19× harder than missing low, so the model learns the 95th percentile.

    Parameters
    ----------
    pred:
        Model output of shape ``[N, Q]`` where ``Q = len(quantiles)``.
        Columns are ordered from lowest to highest quantile.
    target:
        Ground-truth values of shape ``[N]``.
    quantiles:
        The quantile levels corresponding to each column of ``pred``.

    Returns
    -------
    Scalar mean pinball loss.
    """
    if pred.dim() == 1:
        pred = pred.unsqueeze(-1)
    assert pred.shape[1] == len(quantiles), (
        f"pred has {pred.shape[1]} columns but {len(quantiles)} quantiles given"
    )

    target = target.unsqueeze(-1)  # [N, 1]
    errors = target - pred          # [N, Q]

    losses = []
    for i, q in enumerate(quantiles):
        e = errors[:, i]
        losses.append(torch.mean(torch.max(q * e, (q - 1.0) * e)))
    return sum(losses) / len(losses)


def coverage_and_width(
    pred: torch.Tensor,
    target: torch.Tensor,
    lower_idx: int = 0,
    upper_idx: int = 2,
) -> tuple[float, float]:
    """Compute PICP (coverage) and MPIW (mean width) from quantile predictions.

    Parameters
    ----------
    pred:
        ``[N, Q]`` quantile predictions.
    target:
        ``[N]`` ground truth.
    lower_idx, upper_idx:
        Column indices for the lower and upper bounds of the prediction
        interval (default: q05 and q95).

    Returns
    -------
    (picp, mpiw) tuple.
    """
    lower = pred[:, lower_idx]
    upper = pred[:, upper_idx]
    covered = ((target >= lower) & (target <= upper)).float()
    picp = float(covered.mean().item())
    mpiw = float((upper - lower).mean().item())
    return picp, mpiw


"""Training and evaluation helpers for PhysGNNAQ."""







def _get_z_score_90() -> float:
    """Return the configured 90 % z-score."""
    cfg = load_constants(
        Path(__file__).resolve().parent.parent / "configs" / "frozen_constants.yaml"
    )
    return float(cfg["st_gnn"]["z_score_90"])


def gaussian_nll(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Gaussian negative log-likelihood for ``[mean, log_variance]`` outputs."""
    mean, log_var = pred[:, 0], pred[:, 1]
    inv_var = torch.exp(-log_var)
    return torch.mean(0.5 * (inv_var * (target - mean) ** 2 + log_var))


def _observed_mask(y: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Return a boolean mask for observed (non-NaN) targets, optionally
    restricted by ``mask``.
    """
    valid = ~torch.isnan(y)
    if mask is not None:
        valid = valid & mask
    return valid


def _point_prediction(pred: torch.Tensor, uncertainty: str) -> torch.Tensor:
    """Extract the point prediction from model outputs."""
    if uncertainty == "gaussian":
        return pred[:, 0]
    if uncertainty == "quantile":
        return pred[:, 1]  # q50 = median
    return pred.view(-1)


def _compute_metrics(
    pred: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    uncertainty: str,
) -> dict[str, float]:
    """Compute regression metrics on masked, observed targets."""
    valid = _observed_mask(y, mask)
    metrics: dict[str, float] = {
        "n": int(valid.sum().item()),
        "loss": float("nan"),
        "nll": float("nan"),
        "rmse": float("nan"),
        "mae": float("nan"),
        "r2": float("nan"),
        "coverage_90": float("nan"),
    }
    if valid.sum() == 0:
        return metrics

    pred_valid = pred[valid]
    y_valid = y[valid]
    point = _point_prediction(pred_valid, uncertainty)

    if uncertainty == "gaussian":
        metrics["loss"] = float(gaussian_nll(pred_valid, y_valid).item())
        metrics["nll"] = metrics["loss"]
        mean, log_var = pred_valid[:, 0], pred_valid[:, 1]
        std = torch.exp(0.5 * log_var)
        z = _get_z_score_90()
        lower = mean - z * std
        upper = mean + z * std
        metrics["coverage_90"] = float(((y_valid >= lower) & (y_valid <= upper)).float().mean().item())
    elif uncertainty == "quantile":
        metrics["loss"] = float(pinball_loss(pred_valid, y_valid).item())
        metrics["nll"] = float("nan")
        picp, mpiw = coverage_and_width(pred_valid, y_valid)
        metrics["coverage_90"] = picp
        metrics["mpiw"] = mpiw
    else:
        metrics["loss"] = float(torch.nn.functional.mse_loss(point, y_valid).item())
        metrics["nll"] = float("nan")

    metrics["rmse"] = float(torch.sqrt(torch.nn.functional.mse_loss(point, y_valid)).item())
    metrics["mae"] = float(torch.nn.functional.l1_loss(point, y_valid).item())

    y_np = y_valid.detach().cpu().numpy()
    p_np = point.detach().cpu().numpy()
    if len(np.unique(y_np)) > 1:
        metrics["r2"] = float(r2_score(y_np, p_np))
    else:
        metrics["r2"] = float("nan")
    return metrics


def train_epoch(
    model: torch.nn.Module,
    loader: list | torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    uncertainty: str = "gaussian",
    physics_alpha: float | None = None,
    alpha_spatial: float | None = None,
    alpha_temporal: float | None = None,
    prev_pred_callback: object | None = None,
) -> dict[str, float]:
    """Run one training epoch.

    Loss is computed only on nodes where ``data.train_mask`` is ``True`` and
    the target is observed.  Physics regularisation is applied across all nodes
    when ``physics_alpha > 0``.
    """
    if physics_alpha is None or alpha_spatial is None or alpha_temporal is None:
        cfg = load_constants(
            Path(__file__).resolve().parent.parent / "configs" / "frozen_constants.yaml"
        )
        if physics_alpha is None:
            physics_alpha = float(cfg["st_gnn"]["physics_alpha"])
        if alpha_spatial is None:
            alpha_spatial = float(cfg["losses"]["physics"]["alpha_spatial"])
        if alpha_temporal is None:
            alpha_temporal = float(cfg["losses"]["physics"]["alpha_temporal"])

    model.train()
    total_loss = 0.0
    total_supervised = 0.0
    total_physics = 0.0
    n_batches = 0

    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.edge_weight)

        valid = _observed_mask(data.y, data.train_mask)
        if valid.sum() == 0:
            continue

        if uncertainty == "gaussian":
            supervised = gaussian_nll(out[valid], data.y[valid])
        elif uncertainty == "quantile":
            supervised = pinball_loss(out[valid], data.y[valid])
        else:
            supervised = torch.nn.functional.mse_loss(out[valid].view(-1), data.y[valid])

        physics = torch.tensor(0.0, device=device)
        if physics_alpha > 0.0:
            prev = prev_pred_callback(data) if prev_pred_callback is not None else None
            physics, _ = physics_loss(
                out,
                data.edge_index,
                data.edge_weight,
                alpha_spatial=alpha_spatial,
                alpha_temporal=alpha_temporal,
                prev_pred=prev,
            )

        loss = supervised + physics_alpha * physics
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        total_supervised += float(supervised.item())
        total_physics += float(physics.item())
        n_batches += 1

    if n_batches == 0:
        return {"loss": float("nan"), "supervised": float("nan"), "physics": float("nan")}
    return {
        "loss": total_loss / n_batches,
        "supervised": total_supervised / n_batches,
        "physics": total_physics / n_batches,
    }


def eval_epoch(
    model: torch.nn.Module,
    loader: list | torch.utils.data.DataLoader,
    device: torch.device,
    uncertainty: str = "gaussian",
) -> dict[str, dict[str, float]]:
    """Run evaluation over train/val/test masks.

    Returns per-mask metrics keyed by ``train``, ``val`` and ``test``.
    Masks that are absent or empty are still present with NaN values.
    """
    model.eval()
    all_preds: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    all_masks: dict[str, list[torch.Tensor]] = {"train": [], "val": [], "test": []}

    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out = model(data.x, data.edge_index, data.edge_weight)
            all_preds.append(out)
            all_targets.append(data.y)
            for key in all_masks:
                mask = getattr(data, f"{key}_mask", None)
                if mask is None:
                    mask = torch.zeros_like(data.y, dtype=torch.bool)
                all_masks[key].append(mask)

    pred = torch.cat(all_preds, dim=0)
    y = torch.cat(all_targets, dim=0)
    results: dict[str, dict[str, float]] = {}
    for key in all_masks:
        mask = torch.cat(all_masks[key], dim=0)
        results[key] = _compute_metrics(pred, y, mask, uncertainty)
    return results
