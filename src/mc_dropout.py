from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.constants import load_constants

"""MC Dropout inference for epistemic uncertainty estimation.

At test time, keep dropout enabled and run N forward passes. The variance
across passes captures the model's epistemic (knowledge) uncertainty,
complementing the aleatoric (data) uncertainty from quantile outputs.
"""




def mc_dropout_predict(
    model: nn.Module,
    data: Any,
    n_passes: int | None = None,
    device: torch.device = torch.device("cpu"),
) -> dict[str, torch.Tensor]:
    """Run N forward passes with dropout enabled at test time.

    Parameters
    ----------
    model:
        A trained PhysGNNAQ or similar model with dropout layers.
    data:
        A PyG ``Data`` object with ``x``, ``edge_index``, ``edge_weight``.
    n_passes:
        Number of stochastic forward passes. Defaults to
        ``uq.mc_dropout_passes`` from config.
    device:
        Device for computation.

    Returns
    -------
    dict with keys:
        ``mean``: ``[N_nodes]`` mean prediction across passes.
        ``std``:  ``[N_nodes]`` std of predictions (epistemic uncertainty).
        ``all_passes``: ``[n_passes, N_nodes]`` raw outputs.
        ``q05``, ``q50``, ``q95``: ``[N_nodes]`` from pass distribution.
    """
    if n_passes is None:
        cfg = load_constants()
        n_passes = int(cfg.get("uq", {}).get("mc_dropout_passes", 50))

    original_training = model.training
    model.train()  # Enable dropout
    data = data.to(device)

    all_preds: list[torch.Tensor] = []
    with torch.no_grad():
        for _ in range(n_passes):
            out = model(data.x, data.edge_index, data.edge_weight)
            # If model outputs quantiles [N, 3], take q50 (index 1).
            if out.dim() == 2 and out.shape[1] > 1:
                pred = out[:, 1]
            else:
                pred = out.view(-1)
            all_preds.append(pred.cpu())

    # Restore original training state.
    model.train(original_training)

    stacked = torch.stack(all_preds, dim=0)  # [n_passes, N_nodes]
    return {
        "mean": stacked.mean(dim=0),
        "std": stacked.std(dim=0),
        "all_passes": stacked,
        "q05": torch.quantile(stacked.float(), 0.05, dim=0),
        "q50": torch.quantile(stacked.float(), 0.50, dim=0),
        "q95": torch.quantile(stacked.float(), 0.95, dim=0),
    }
