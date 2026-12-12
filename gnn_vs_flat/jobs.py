"""One training job = (model name, config index, seed, fold). Lives in its own module so worker
processes can import it. "name@k3" is a graph model that keeps only each cell's top 3 neighbors
(by handover share) and gets no summary of the rest."""
import numpy as np
import torch
from sklearn.metrics import log_loss

from . import data
from .features import flat_pooled, handover_rank
from .models import SEARCH_SPACE
from .training import fit, split

LABEL = "spill_effect"
_cache = {}


def dataset():
    if "data" not in _cache:
        _cache["data"] = data.load(LABEL)
    return _cache["data"]


def base(name):
    return name.split("@")[0]


def make_inputs(name):
    d = dataset()
    if base(name) == "ego_mlp":
        return (torch.from_numpy(data.standardise(d["x"])),)
    if base(name).startswith("flat"):
        k = int(base(name).split("_")[-1].split("+")[0])
        return (torch.from_numpy(flat_pooled(d, k)),)
    x, e = data.standardise(d["x"]), data.standardise(d["e"])
    src, dst = d["src"], d["dst"]
    if "@k" in name:
        keep = handover_rank(d) < int(name.split("@k")[1])
        e, src, dst = e[keep], src[keep], dst[keep]
    return (torch.from_numpy(x), torch.from_numpy(e), torch.from_numpy(src), torch.from_numpy(dst))


def worker_init():
    torch.set_num_threads(1)


def run(name, config, seed, fold, info=None):
    if name not in _cache:
        _cache[name] = make_inputs(name)
    labels = dataset()["y"]
    train, val, test = split(len(labels), seed, fold)
    prob = fit(base(name), SEARCH_SPACE[base(name)][config], _cache[name], labels, train, val, seed, info)
    pred = prob.argmax(1)
    return dict(job=(name, config, seed, fold),
                val_loss=log_loss(labels[val], prob[val], labels=[0, 1, 2]),
                val_acc=(pred[val] == labels[val]).mean(), train_acc=(pred[train] == labels[train]).mean(),
                test_pred=pred[test])


def fit_one(job):
    return run(*job)
