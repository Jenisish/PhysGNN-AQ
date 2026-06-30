from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, SAGEConv

"""PhysGNN-AQ: GRU + GraphSAGE + quantile head for PM2.5 estimation.

This is the guide-aligned architecture replacing the original STGNN:
  Input [N, T=7, F] → GRU per node → GraphSAGE ×3 → quantile head (q05/q50/q95).

Softplus-delta parameterisation guarantees monotone quantiles by construction.
"""




class PhysGNNAQ(nn.Module):
    """Spatio-temporal graph network with GRU encoder and quantile output.

    Parameters
    ----------
    in_channels:
        Number of per-node features (F).
    hidden_channels:
        Hidden dimension for GNN layers.
    gru_hidden:
        Hidden dimension for the GRU temporal encoder.
    temporal_window:
        Number of daily time-steps (T) the GRU reads.
    num_layers:
        Number of GraphSAGE (or GAT) message-passing layers.
    dropout:
        Dropout probability.
    uncertainty:
        ``'quantile'`` → 3 outputs (q05, q50, q95) via softplus-delta.
        ``'none'``     → 1 deterministic output (MSE mode).
        ``'gaussian'`` → 2 outputs (mean, log_var) for backward compat.
    conv_type:
        ``'sage'`` (inductive, recommended) or ``'gat'`` (ablation).
    gat_heads:
        Attention heads when ``conv_type='gat'``.
    skip_input:
        Concatenate raw GRU output to the GNN output before the head.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        gru_hidden: int = 128,
        temporal_window: int = 7,
        num_layers: int = 3,
        dropout: float = 0.3,
        uncertainty: str = "quantile",
        conv_type: str = "sage",
        gat_heads: int = 1,
        skip_input: bool = True,
    ):
        super().__init__()
        valid_unc = {"quantile", "gaussian", "none"}
        if uncertainty not in valid_unc:
            raise ValueError(f"uncertainty must be one of {valid_unc}")
        valid_conv = {"sage", "gat"}
        if conv_type not in valid_conv:
            raise ValueError(f"conv_type must be one of {valid_conv}")

        self.uncertainty = uncertainty
        self.conv_type = conv_type
        self.num_layers = num_layers
        self.dropout = dropout
        self.skip_input = skip_input
        self.temporal_window = temporal_window
        self.in_channels = in_channels

        # --- Temporal encoder ---
        self.gru = nn.GRU(
            input_size=in_channels,
            hidden_size=gru_hidden,
            batch_first=True,
        )
        gru_out_dim = gru_hidden

        # --- Spatial projection ---
        self.proj = nn.Linear(gru_out_dim, hidden_channels)

        # --- Graph convolution layers ---
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for _ in range(num_layers):
            if conv_type == "sage":
                self.convs.append(SAGEConv(hidden_channels, hidden_channels))
            else:
                if hidden_channels % gat_heads != 0:
                    raise ValueError(
                        "hidden_channels must be divisible by gat_heads"
                    )
                self.convs.append(
                    GATConv(
                        hidden_channels,
                        hidden_channels // gat_heads,
                        heads=gat_heads,
                        concat=True,
                        dropout=dropout,
                        edge_dim=1,
                    )
                )
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        # --- Prediction head ---
        head_in = hidden_channels + (gru_out_dim if skip_input else 0)

        if uncertainty == "quantile":
            # Three separate linear layers for the softplus-delta trick.
            self._head_base = nn.Sequential(
                nn.Linear(head_in, hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self._q05_head = nn.Linear(hidden_channels, 1)
            self._delta50_head = nn.Linear(hidden_channels, 1)
            self._delta95_head = nn.Linear(hidden_channels, 1)
        elif uncertainty == "gaussian":
            self.head = nn.Sequential(
                nn.Linear(head_in, hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels, 2),
            )
        else:
            self.head = nn.Sequential(
                nn.Linear(head_in, hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels, 1),
            )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x:
            Node features.  Shape ``[N, T, F]`` (temporal) or ``[N, F]``
            (single snapshot — the GRU receives a length-1 sequence).
        edge_index:
            ``[2, E]`` COO edge list.
        edge_weight:
            ``[E]`` edge weights (optional).

        Returns
        -------
        Tensor of shape ``[N, out_channels]``.
        """
        # --- Temporal encoding ---
        if x.dim() == 2:
            x_seq = x.unsqueeze(1)  # [N, 1, F]
        else:
            x_seq = x  # [N, T, F]

        gru_out, _ = self.gru(x_seq)           # [N, T, gru_hidden]
        h_temporal = gru_out[:, -1, :]          # [N, gru_hidden]  last step

        # --- Spatial encoding ---
        h = torch.relu(self.proj(h_temporal))   # [N, hidden]

        for conv, bn in zip(self.convs, self.bns):
            if self.conv_type == "gat":
                edge_attr = (
                    edge_weight.unsqueeze(-1) if edge_weight is not None else None
                )
                out = conv(h, edge_index, edge_attr=edge_attr)
            else:
                # SAGEConv accepts edge_weight in recent PyG versions; older
                # versions raise TypeError.  Try weighted, fall back to unweighted
                # so the model remains portable across PyG versions.
                try:
                    out = conv(h, edge_index, edge_weight=edge_weight)
                except TypeError:
                    out = conv(h, edge_index)
            out = bn(out)
            out = torch.relu(out)
            out = h + out  # residual
            out = F.dropout(out, p=self.dropout, training=self.training)
            h = out

        # --- Skip connection ---
        if self.skip_input:
            h = torch.cat([h, h_temporal], dim=-1)

        # --- Head ---
        if self.uncertainty == "quantile":
            h_base = self._head_base(h)
            q05 = self._q05_head(h_base)                       # [N, 1]
            q50 = q05 + F.softplus(self._delta50_head(h_base))  # q50 ≥ q05
            q95 = q50 + F.softplus(self._delta95_head(h_base))  # q95 ≥ q50
            return torch.cat([q05, q50, q95], dim=-1)           # [N, 3]
        else:
            return self.head(h)
