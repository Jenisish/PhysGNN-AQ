from __future__ import annotations
import torch
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.metrics import r2_score
from src.constants import load_constants

"""Physics-informed regularisation losses for ST-GNN predictions."""




def _point_value(pred: torch.Tensor) -> torch.Tensor:
    """Extract the point prediction used by physics terms.

    Quantile outputs use q50 (column 1); Gaussian/other use column 0;
    1-D inputs are returned unchanged.
    """
    if pred.dim() > 1:
        if pred.shape[1] == 3:
            return pred[:, 1]
        return pred[:, 0]
    return pred


def _aod_consistency_loss(
    pred_value: torch.Tensor,
    aod: torch.Tensor,
    rh: torch.Tensor,
    blh: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Soft AOD-monotonicity / gradient-consistency loss on unlabeled nodes.

    The relationship ``PM2.5 ~ AOD * (1/(1-RH/100))^0.6 / (BLH+100)`` is not a
    universal physical law, but it encodes the expected qualitative behaviour:
    higher aerosol optical depth, higher humidity (hygroscopic growth) and a
    lower boundary-layer lid should be associated with higher surface PM2.5.
    The loss compares the z-score of the model's point prediction with the
    z-score of this physics-informed proxy.  Because the proxy is only a soft
    constraint, the loss is applied to unlabeled nodes so it cannot circularly
    reinforce the same information already present in the engineered feature.

    RH is clipped at 99 % to avoid division by zero; BLH is clipped at 1 m.
    Rows with NaN AOD/RH/BLH are excluded from the loss.
    """
    valid = (
        mask
        & torch.isfinite(aod)
        & torch.isfinite(rh)
        & torch.isfinite(blh)
    )
    if valid.sum() == 0:
        return torch.tensor(0.0, device=pred_value.device)

    pred_m = pred_value[valid]
    aod_m = aod[valid]
    rh_m = rh[valid]
    blh_m = blh[valid]

    # Soft physics proxy.  RH in %, BLH in m.
    rh_frac = torch.clamp(rh_m / 100.0, max=0.99)
    proxy = aod_m * (1.0 / (1.0 - rh_frac)) ** 0.6 / (torch.clamp(blh_m, min=1.0) + 100.0)

    def _zscore(t: torch.Tensor) -> torch.Tensor:
        return (t - t.mean()) / (t.std(unbiased=False) + eps)

    return torch.nn.functional.mse_loss(_zscore(pred_m), _zscore(proxy))


def _wind_direction_loss(
    pred_value: torch.Tensor,
    edge_index: torch.Tensor,
    wind_align: torch.Tensor | None,
) -> torch.Tensor:
    """Wind-direction soft constraint.

    Sign convention: ``wind_align`` for edge ``i -> j`` is the cosine of the
    angle between the vector from ``i`` to ``j`` and the wind vector at the
    target ``j``.  It is positive when wind at ``j`` blows from ``i`` toward
    ``j`` (i.e. pollution from ``i`` is advected toward ``j``).  The loss
    penalises cases where ``pred[j] < pred[i]`` while ``wind_align > 0``.

    This is a soft monotonicity constraint on downwind concentration
    gradients, not a full advection-diffusion PDE.
    """
    n_edges = edge_index.shape[1]
    if n_edges == 0:
        return torch.tensor(0.0, device=pred_value.device)

    src, dst = edge_index[0], edge_index[1]
    diff = pred_value[dst] - pred_value[src]
    if wind_align is None:
        return torch.tensor(0.0, device=pred_value.device)

    penalty = torch.relu(-diff * wind_align)
    return penalty.mean()


def physics_loss(
    pred: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor | None = None,
    alpha_spatial: float = 1.0,
    alpha_temporal: float = 1.0,
    alpha_aod: float = 0.0,
    alpha_wind: float = 0.0,
    prev_pred: torch.Tensor | None = None,
    aod: torch.Tensor | None = None,
    rh: torch.Tensor | None = None,
    blh: torch.Tensor | None = None,
    train_mask: torch.Tensor | None = None,
    unlabeled_mask: torch.Tensor | None = None,
    wind_align: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute physics-informed regularisation losses.

    The loss has four terms:

    * Spatial smoothness: ``MSE(pred[src] - pred[dst])`` over graph edges,
      weighted by ``edge_weight`` when provided.
    * Temporal smoothness: ``MSE(pred[t] - pred[t-1])`` across consecutive
      daily snapshots.
    * AOD consistency: z-score MSE between predictions and the RH/BLH-adjusted
      AOD proxy, applied only to unlabeled (non-train) nodes.
    * Wind direction: penalises concentration gradients that contradict wind
      transport along directed edges.

    Parameters
    ----------
    pred:
        Predictions of shape ``[n_nodes, ...]``.  For quantile outputs the
        median channel (``pred[:, 1]``) is treated as the point prediction.
    edge_index:
        Edge index of shape ``[2, n_edges]``.
    edge_weight:
        Optional edge weights of shape ``[n_edges]``.  Defaults to uniform
        weights.
    alpha_spatial, alpha_temporal, alpha_aod, alpha_wind:
        Weights for the four loss terms.
    prev_pred:
        Optional predictions from the previous daily snapshot.
    aod, rh, blh:
        AOD, relative humidity (%), and boundary-layer height values of shape
        ``[n_nodes]``.  Required when ``alpha_aod > 0``.
    train_mask:
        Boolean mask of labeled training nodes.  The AOD-consistency loss is
        computed on ``~train_mask`` by default, unless ``unlabeled_mask`` is
        provided.
    unlabeled_mask:
        Explicit boolean mask for nodes where AOD-consistency applies.
    wind_align:
        Edge attribute of shape ``[n_edges]`` giving cosine wind alignment for
        each directed edge.  Required when ``alpha_wind > 0``.

    Returns
    -------
    loss:
        Scalar regularisation loss.
    components:
        Dictionary with ``spatial``, ``temporal``, ``aod``, ``wind`` and
        ``total`` values.
    """
    pred_value = _point_value(pred)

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
        prev_value = _point_value(prev_pred)
        temporal = ((pred_value - prev_value) ** 2).mean()

    aod_loss = torch.tensor(0.0, device=device)
    if alpha_aod > 0.0:
        if aod is None or rh is None or blh is None:
            raise ValueError("aod, rh and blh are required when alpha_aod > 0")
        if unlabeled_mask is None:
            if train_mask is None:
                raise ValueError(
                    "train_mask or unlabeled_mask is required when alpha_aod > 0"
                )
            unlabeled_mask = ~train_mask
        aod_loss = _aod_consistency_loss(pred_value, aod, rh, blh, unlabeled_mask)

    wind_loss = torch.tensor(0.0, device=device)
    if alpha_wind > 0.0:
        wind_loss = _wind_direction_loss(pred_value, edge_index, wind_align)

    total = (
        alpha_spatial * spatial
        + alpha_temporal * temporal
        + alpha_aod * aod_loss
        + alpha_wind * wind_loss
    )
    components = {
        "spatial": float(spatial.item()),
        "temporal": float(temporal.item()),
        "aod": float(aod_loss.item()),
        "wind": float(wind_loss.item()),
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
    alpha_aod: float | None = None,
    alpha_wind: float | None = None,
    prev_pred_callback: object | None = None,
) -> dict[str, float]:
    """Run one training epoch.

    Loss is computed only on nodes where ``data.train_mask`` is ``True`` and
    the target is observed.  Physics regularisation is applied across all nodes
    when the corresponding alpha is positive.  AOD-consistency is restricted to
    non-train nodes to avoid circularity.
    """
    cfg = load_constants(
        Path(__file__).resolve().parent.parent / "configs" / "frozen_constants.yaml"
    )
    if physics_alpha is None:
        physics_alpha = float(cfg["st_gnn"]["physics_alpha"])
    if alpha_spatial is None:
        alpha_spatial = float(cfg["losses"]["physics"]["alpha_spatial"])
    if alpha_temporal is None:
        alpha_temporal = float(cfg["losses"]["physics"]["alpha_temporal"])
    if alpha_aod is None:
        alpha_aod = float(cfg["losses"]["physics"].get("alpha_aod", 0.0))
    if alpha_wind is None:
        alpha_wind = float(cfg["losses"]["physics"].get("alpha_wind", 0.0))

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
        if physics_alpha > 0.0 or alpha_aod > 0.0 or alpha_wind > 0.0:
            prev = prev_pred_callback(data) if prev_pred_callback is not None else None
            physics_kwargs: dict[str, Any] = {
                "alpha_spatial": alpha_spatial,
                "alpha_temporal": alpha_temporal,
                "alpha_aod": alpha_aod,
                "alpha_wind": alpha_wind,
                "prev_pred": prev,
                "train_mask": getattr(data, "train_mask", None),
            }
            if alpha_aod > 0.0:
                for col in ("aod", "rh", "blh"):
                    if hasattr(data, col):
                        physics_kwargs[col] = getattr(data, col)
            if alpha_wind > 0.0 and hasattr(data, "wind_align"):
                physics_kwargs["wind_align"] = data.wind_align

            physics, _ = physics_loss(out, data.edge_index, data.edge_weight, **physics_kwargs)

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
