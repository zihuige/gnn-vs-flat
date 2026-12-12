"""Flat features: own cell | k neighbor slots (by handover share) | pooled remainder."""
import numpy as np

from .data import standardise


def handover_rank(d):
    """Position of each edge's neighbor among its cell's neighbors, largest handover share first."""
    src = d["src"]
    order = np.lexsort((-d["w"], src))
    rank = np.empty(len(src), int)
    rank[order] = np.arange(len(src)) - np.searchsorted(src[order], src[order])
    return rank


def flat_pooled(d, k):
    """One row per cell:  own features, k slots [edge, neighbor, present], then for the neighbors
    beyond the k-th: mean and total of [edge, neighbor] features, and how many there are."""
    x_raw, e_raw, src, dst, n = d["x"], d["e"], d["src"], d["dst"], d["n"]
    x, e = standardise(x_raw), standardise(e_raw)
    rank = handover_rank(d)

    slot = np.zeros((n, k, e.shape[1] + x.shape[1] + 1), np.float32)
    top = rank < k
    slot[src[top], rank[top]] = np.column_stack([e[top], x[dst[top]], np.ones(top.sum())])

    rest = ~top
    count = np.bincount(src[rest], minlength=n).astype(np.float32)
    mean = np.zeros((n, e.shape[1] + x.shape[1]), np.float32)
    total = np.zeros_like(mean)
    np.add.at(mean, src[rest], np.column_stack([e, x[dst]])[rest])
    np.add.at(total, src[rest], np.column_stack([e_raw, x_raw[dst]])[rest])    # totals use raw values
    mean /= np.maximum(count, 1)[:, None]
    pooled = np.column_stack([mean, standardise(total), standardise(count[:, None])])
    return np.column_stack([x, slot.reshape(n, -1), pooled]).astype(np.float32)
