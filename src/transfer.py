from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.constants import load_constants

"""Transfer learning: zero-shot and few-shot evaluation on a held-out city.

The plan evaluates whether a model trained on Delhi/Mumbai/Pune can
generalise to Lucknow with zero or few labelled stations.
"""




def zero_shot_transfer(
    model: nn.Module,
    target_loader: list,
    device: torch.device,
    uncertainty: str = "quantile",
) -> dict[str, float]:
    """Evaluate a pre-trained model on a held-out city with no fine-tuning.

    Parameters
    ----------
    model:
        A trained PhysGNNAQ model.
    target_loader:
        List of PyG Data objects for the target city.
    device:
        Computation device.
    uncertainty:
        Uncertainty mode matching the model's training mode.

    Returns
    -------
    dict with ``rmse``, ``mae``, ``r2``, and optionally ``picp``, ``mpiw``.
    """
    from src.st_gnn import eval_epoch

    model.to(device)
    metrics = eval_epoch(model, target_loader, device, uncertainty=uncertainty)
    # Flatten: eval_epoch returns {split_name: {metric: value}}.
    flat: dict[str, float] = {}
    for split_name, split_metrics in metrics.items():
        if isinstance(split_metrics, dict):
            for k, v in split_metrics.items():
                flat[k] = v
    return flat


def few_shot_transfer(
    model: nn.Module,
    target_loader_train: list,
    target_loader_eval: list,
    device: torch.device,
    k: int = 1,
    lr_scale: float = 0.1,
    max_epochs: int = 20,
    uncertainty: str = "quantile",
    patience: int = 5,
) -> dict[str, float]:
    """Fine-tune with k target-city stations, evaluate on the rest.

    Parameters
    ----------
    model:
        A pre-trained PhysGNNAQ model (will be deep-copied).
    target_loader_train:
        Training data from the target city (k stations only).
    target_loader_eval:
        Evaluation data from the target city (remaining stations).
    k:
        Number of target-city stations used for fine-tuning.
    lr_scale:
        Fraction of the original learning rate for fine-tuning.
    max_epochs:
        Maximum fine-tuning epochs.
    uncertainty:
        Uncertainty mode.
    patience:
        Early stopping patience.

    Returns
    -------
    dict with ``rmse``, ``mae``, ``r2``, ``k``, ``n_finetune_epochs``.
    """
    from src.st_gnn import eval_epoch, train_epoch

    cfg = load_constants()
    base_lr = float(cfg["st_gnn"]["lr"])
    ft_lr = base_lr * lr_scale

    # Deep copy to avoid mutating the source model.
    ft_model = copy.deepcopy(model)
    ft_model.to(device)
    optimizer = torch.optim.AdamW(ft_model.parameters(), lr=ft_lr)

    best_val_loss = float("inf")
    epochs_no_improve = 0
    best_epoch = 0

    for epoch in range(1, max_epochs + 1):
        train_epoch(
            ft_model, target_loader_train, optimizer, device,
            uncertainty=uncertainty, physics_alpha=0.0,
        )
        val_metrics = eval_epoch(ft_model, target_loader_eval, device, uncertainty=uncertainty)

        val_flat = {}
        for split_metrics in val_metrics.values():
            if isinstance(split_metrics, dict):
                val_flat.update(split_metrics)

        val_loss = val_flat.get("loss", val_flat.get("rmse", float("inf")))
        if np.isnan(val_loss):
            val_loss = float("inf")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k_: v.cpu().clone() for k_, v in ft_model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_state is not None:
        ft_model.load_state_dict(best_state)

    final = eval_epoch(ft_model, target_loader_eval, device, uncertainty=uncertainty)
    flat: dict[str, float] = {"k": float(k), "n_finetune_epochs": float(best_epoch)}
    for split_metrics in final.values():
        if isinstance(split_metrics, dict):
            flat.update(split_metrics)
    return flat


def run_transfer_experiment(
    model: nn.Module,
    target_loader_full: list,
    target_loader_train_factory: callable,
    target_loader_eval_factory: callable,
    device: torch.device,
    fewshot_k_values: list[int] | None = None,
    uncertainty: str = "quantile",
) -> pd.DataFrame:
    """Full transfer experiment: zero-shot + few-shot at k=1,2,3.

    Parameters
    ----------
    model:
        Pre-trained model.
    target_loader_full:
        Full target-city data for zero-shot evaluation.
    target_loader_train_factory:
        Callable(k) → list of Data for fine-tuning with k stations.
    target_loader_eval_factory:
        Callable(k) → list of Data for evaluation (remaining stations).
    fewshot_k_values:
        List of k values for few-shot experiments.

    Returns
    -------
    DataFrame with one row per experiment (zero-shot + each k).
    """
    if fewshot_k_values is None:
        cfg = load_constants()
        fewshot_k_values = cfg.get("transfer", {}).get("fewshot_k", [1, 2, 3])

    results: list[dict[str, Any]] = []

    # Zero-shot
    zs = zero_shot_transfer(model, target_loader_full, device, uncertainty)
    zs["experiment"] = "zero_shot"
    zs["k"] = 0
    results.append(zs)

    # Few-shot
    for k in fewshot_k_values:
        train_loader = target_loader_train_factory(k)
        eval_loader = target_loader_eval_factory(k)
        fs = few_shot_transfer(
            model, train_loader, eval_loader, device, k=k, uncertainty=uncertainty
        )
        fs["experiment"] = f"few_shot_k{k}"
        results.append(fs)

    return pd.DataFrame(results)
