"""Building blocks: an MLP, the textbook graph layers, and the edge-attention layer.

Edge i->j means "cell i listens to neighbor j". Layers take x (cells x features),
e (edges x features) and the edge index arrays src, dst.
"""
import torch
from torch import nn


def mlp(sizes, dropout=0.0):
    layers = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b), nn.GELU(), nn.Dropout(dropout)]
    return nn.Sequential(*layers, nn.Linear(sizes[-2], sizes[-1]))


def scatter_sum(values, index, n):
    return torch.zeros((n,) + values.shape[1:]).index_add_(0, index, values)


class GCN(nn.Module):
    """D^-1/2 (A + I) D^-1/2 X W."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.lin = nn.Linear(dim, hidden)

    def forward(self, x, e, src, dst):
        n = len(x)
        loop = torch.arange(n)
        s, d = torch.cat([src, loop]), torch.cat([dst, loop])
        deg = scatter_sum(torch.ones(len(s)), s, n)
        norm = 1 / (deg[s] * deg[d]).sqrt()
        return scatter_sum(self.lin(x)[d] * norm[:, None], s, n)


class SAGE(nn.Module):
    """GraphSAGE-mean: W [x_i ; mean over neighbors of x_j]."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.lin = nn.Linear(2 * dim, hidden)

    def forward(self, x, e, src, dst):
        n = len(x)
        mean = scatter_sum(x[dst], src, n) / scatter_sum(torch.ones(len(src)), src, n)[:, None]
        return self.lin(torch.cat([x, mean], 1))


class GATv2(nn.Module):
    """GATv2 with self-loops; optionally edge features inside the attention score.

        z     = leaky_relu(W_own x_i + W_nbr x_j [+ W_edge e_ij])
        alpha = softmax_j(a . z)
        h_i   = sum_j alpha_ij W_nbr x_j          (the edge never enters the value)
    """

    def __init__(self, dim, hidden, edge_dim=0, heads=4):
        super().__init__()
        self.heads, self.size = heads, hidden // heads
        self.left, self.right = nn.Linear(dim, hidden), nn.Linear(dim, hidden)
        self.edge = nn.Linear(edge_dim, hidden, bias=False) if edge_dim else None
        self.att = nn.Parameter(torch.randn(heads, self.size) / self.size ** 0.5)

    def forward(self, x, e, src, dst):
        n = len(x)
        loop = torch.arange(n)
        s, d = torch.cat([src, loop]), torch.cat([dst, loop])
        value = self.right(x)[d]
        z = self.left(x)[s] + value
        if self.edge is not None:
            z = z + self.edge(torch.cat([e, torch.zeros(n, e.shape[1])]))      # self-loops: zero edge
        z = nn.functional.leaky_relu(z, 0.2).view(-1, self.heads, self.size)
        score = (z * self.att).sum(-1)
        expo = (score - score.max()).exp()
        att = expo / (scatter_sum(expo, s, n)[s] + 1e-16)
        return scatter_sum((value.view(-1, self.heads, self.size) * att[:, :, None]).flatten(1), s, n)


class EdgeAttentionLayer(nn.Module):
    """Cell i attends over its neighbors j; messages see h_i, h_j and the edge i->j.

        m_ij  = MLP([h_i, h_j, e_ij])
        alpha = softmax_j(linear(gelu(m_ij)))
        h_i'  = LayerNorm(h_i + MLP([h_i, sum_j alpha_ij m_ij]))
    """

    def __init__(self, hidden, edge_dim, heads=4):
        super().__init__()
        self.heads = heads
        self.message = mlp([2 * hidden + edge_dim, hidden, hidden])
        self.score = nn.Linear(hidden, heads)
        self.update = mlp([2 * hidden, hidden, hidden])
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h, e, src, dst):
        n, d = h.shape
        m = self.message(torch.cat([h[src], h[dst], e], 1))
        score = self.score(nn.functional.gelu(m))                              # (edges, heads)
        expo = (score - score.max()).exp()
        att = expo / (scatter_sum(expo, src, n)[src] + 1e-9)
        agg = scatter_sum((m.view(len(src), self.heads, -1) * att[:, :, None]).reshape(len(src), d), src, n)
        return self.norm(h + self.update(torch.cat([h, agg], 1)))
