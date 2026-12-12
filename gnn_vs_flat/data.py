"""Load the network from data/*.csv.

Every column of nodes.csv and edges.csv except the id columns is a model input.
Edge i->j means "cell i listens to neighbor j" (one row per direction).
"""
import hashlib
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FILES = ("nodes.csv", "edges.csv", "labels.csv")
MORPHOLOGY_COLUMNS = ("is_urban", "is_suburban", "is_rural")


def _read(name, id_columns):
    """Return ({id column: int array}, feature column names, float32 feature matrix)."""
    with open(DATA_DIR / name) as f:
        header = f.readline().strip().split(",")
        columns = list(zip(*(line.strip().split(",") for line in f)))
    ids = {k: np.array(columns[header.index(k)], np.int64) for k in id_columns}
    names = [h for h in header if h not in id_columns]
    values = np.column_stack([np.array(columns[header.index(h)], np.float32) for h in names])
    return ids, names, values


def load(label="spill_effect"):
    """Return a dict with n, x (node features), e (edge features), src, dst, w, types, y."""
    node_ids, node_names, x = _read("nodes.csv", ["cell_id"])
    edge_ids, edge_names, e = _read("edges.csv", ["src", "dst"])
    label_ids, label_names, labels = _read("labels.csv", ["cell_id"])
    n = len(x)
    assert np.array_equal(node_ids["cell_id"], np.arange(n)), "cell_id must be 0..n-1 in order"
    assert np.array_equal(label_ids["cell_id"], node_ids["cell_id"]), "labels do not match nodes"
    return dict(
        n=n, x=x, e=e, src=edge_ids["src"], dst=edge_ids["dst"],
        w=e[:, edge_names.index("handover_share")],
        types=x[:, [node_names.index(c) for c in MORPHOLOGY_COLUMNS]].argmax(1),
        y=labels[:, label_names.index(label)].astype(np.int64),
        node_names=node_names, edge_names=edge_names,
    )


def fingerprint():
    """Short hash of the data files, logged with every run."""
    return hashlib.sha1(b"".join((DATA_DIR / name).read_bytes() for name in FILES)).hexdigest()[:10]


def standardise(z):
    return ((z - z.mean(0)) / (z.std(0) + 1e-6)).astype(np.float32)
