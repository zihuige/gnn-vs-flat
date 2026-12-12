"""The models compared in the experiment, and their hyperparameter grids.

Names:  ego_mlp | flat_{xgb,mlp}_{3,6,9}+o | gcn | gcn_own | sage | gatv2 | gatv2_edge
        enc_{gcn,sage,gatv2,gatv2_edge} (per-cell encoder before aggregation) | edge_attn
"""
from itertools import product

import torch
from torch import nn

from .layers import GCN, SAGE, EdgeAttentionLayer, GATv2, mlp

KS = (3, 6, 9)


def grid(**options):
    return [dict(zip(options, v)) for v in product(*options.values())]


MLP_GRID = grid(hidden=[32, 64, 128], lr=[3e-3, 1e-2], wd=[1e-2, 0.3], dropout=[0.1, 0.3])
XGB_GRID = grid(max_depth=[2, 3, 4, 6], learning_rate=[0.03, 0.1], min_child_weight=[1, 5])
GNN_GRID = grid(hidden=[32, 64], lr=[3e-3, 1e-2], wd=[1e-2, 0.3])

GRAPH_MODELS = ["gcn", "gcn_own", "sage", "gatv2", "gatv2_edge",
                "enc_gcn", "enc_sage", "enc_gatv2", "enc_gatv2_edge", "edge_attn"]
SEARCH_SPACE = {"ego_mlp": MLP_GRID,
                **{f"flat_mlp_{k}+o": MLP_GRID for k in KS},
                **{f"flat_xgb_{k}+o": XGB_GRID for k in KS},
                **{name: GNN_GRID for name in GRAPH_MODELS}}


class GraphNet(nn.Module):
    """One graph layer + the same MLP head for every graph model.

    skip=True lets the head see the cell's own features next to the aggregate."""

    def __init__(self, conv, hidden, dim, skip=False):
        super().__init__()
        self.conv, self.skip = conv, skip
        self.head = mlp([hidden + (dim if skip else 0), hidden, 3])

    def forward(self, x, e, src, dst):
        h = nn.functional.gelu(self.conv(x, e, src, dst))
        return self.head(torch.cat([h, x], 1) if self.skip else h)


class Encoded(nn.Module):
    """A small MLP encodes every cell BEFORE neighbors are aggregated."""

    def __init__(self, dim, edge_dim, hidden, kind):
        super().__init__()
        self.encode = mlp([dim, hidden, hidden])
        conv = {"gcn": lambda: GCN(hidden, hidden),
                "sage": lambda: SAGE(hidden, hidden),
                "gatv2": lambda: GATv2(hidden, hidden),
                "gatv2_edge": lambda: GATv2(hidden, hidden, edge_dim=edge_dim)}[kind]()
        self.net = GraphNet(conv, hidden, hidden, skip=True)

    def forward(self, x, e, src, dst):
        return self.net(self.encode(x), e, src, dst)


class EdgeAttentionNet(nn.Module):
    """Encoder, one edge-attention layer, MLP head."""

    def __init__(self, dim, edge_dim, hidden=64):
        super().__init__()
        self.encode = mlp([dim, hidden, hidden])
        self.layer = EdgeAttentionLayer(hidden, edge_dim)
        self.head = mlp([hidden, hidden, 3])

    def forward(self, x, e, src, dst):
        return self.head(self.layer(self.encode(x), e, src, dst))


def make_model(name, hp, dim, edge_dim=0):
    """Build a neural model by name. (XGBoost models are built in training.fit.)"""
    h = hp["hidden"]
    if name == "ego_mlp" or name.startswith("flat_mlp"):
        return mlp([dim, h, h, 3], dropout=hp["dropout"])
    if name.startswith("enc_"):
        return Encoded(dim, edge_dim, h, name[len("enc_"):])
    if name == "edge_attn":
        return EdgeAttentionNet(dim, edge_dim, h)
    conv = {"gcn": GCN, "gcn_own": GCN, "sage": SAGE, "gatv2": GATv2}.get(name)
    conv = GATv2(dim, h, edge_dim=edge_dim) if name == "gatv2_edge" else conv(dim, h)
    return GraphNet(conv, h, dim, skip=name == "gcn_own")
