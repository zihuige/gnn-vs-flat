"""Cross-validation split, training of one configuration, and evaluation metrics."""
import copy
import time

import numpy as np
import torch                       # must be imported before xgboost (it provides the OpenMP runtime)
import xgboost as xgb
from sklearn.metrics import f1_score, recall_score
from torch import nn

from .models import make_model

SEEDS, FOLDS = 3, 5
MAX_EPOCHS, PATIENCE = 500, 60


def split(n, seed, fold):
    """5 random folds over cells: fold `fold` tests, the next one validates, the other three train."""
    folds = np.array_split(np.random.default_rng(seed).permutation(n), FOLDS)
    val = (fold + 1) % FOLDS
    train = np.concatenate([folds[i] for i in range(FOLDS) if i not in (fold, val)])
    return train, folds[val], folds[fold]


def fit(name, hp, inputs, labels, train, val, seed, info=None):
    """Train one configuration; early stopping uses the validation cells.

    `inputs` is (features,) for flat models and (x, e, src, dst) for graph models. Returns class
    probabilities for ALL cells. Pass a dict as `info` to also collect training seconds, inference
    seconds for all cells, and model size (tree nodes or weights)."""
    torch.manual_seed(seed)
    if name.startswith("flat_xgb"):
        X = inputs[0].numpy()
        model = xgb.XGBClassifier(n_estimators=600, early_stopping_rounds=40, subsample=0.8,
                                  colsample_bytree=0.8, reg_lambda=1.0, n_jobs=1,
                                  random_state=seed, **hp)
        t0 = time.perf_counter()
        model.fit(X[train], labels[train], eval_set=[(X[val], labels[val])], verbose=False)
        train_s = time.perf_counter() - t0

        def predict():
            return model.predict_proba(X)

        if info is not None:
            info["size"] = len(model.get_booster()[: model.best_iteration + 1].trees_to_dataframe())
    else:
        y = torch.from_numpy(labels).long()
        model = make_model(name, hp, inputs[0].shape[1], inputs[1].shape[1] if len(inputs) > 1 else 0)
        t0 = time.perf_counter()
        opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
        best, state, bad = np.inf, None, 0
        for _ in range(MAX_EPOCHS):
            model.train()
            opt.zero_grad()
            nn.functional.cross_entropy(model(*inputs)[train], y[train]).backward()
            opt.step()
            model.eval()
            with torch.no_grad():
                loss = nn.functional.cross_entropy(model(*inputs)[val], y[val]).item()
            if loss < best - 1e-4:
                best, state, bad = loss, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        train_s = time.perf_counter() - t0
        model.load_state_dict(state)
        model.eval()

        def predict():
            with torch.no_grad():
                return model(*inputs).softmax(1).numpy()

        if info is not None:
            info["size"] = sum(p.numel() for p in model.parameters())

    prob = predict()
    if info is not None:
        times = []
        for _ in range(20):
            t0 = time.perf_counter()
            predict()
            times.append(time.perf_counter() - t0)
        info.update(train_s=train_s, infer_s=float(np.median(times)))
    return prob


def test_metrics(preds, labels):
    """preds[seed][fold] = predictions for that fold's test cells -> metrics averaged over seeds."""
    rows = []
    for seed, folds in preds.items():
        pred = np.zeros(len(labels), int)
        for fold, p in folds.items():
            pred[split(len(labels), seed, fold)[2]] = p
        rows.append([(pred == labels).mean(), f1_score(labels, pred, average="macro"),
                     *recall_score(labels, pred, average=None)])
    names = ["test_acc", "test_macro_f1", "recall_degrade", "recall_no_change", "recall_improve"]
    out = dict(zip(names, np.mean(rows, 0)))
    out["test_acc_sd"] = np.std(rows, 0)[0]
    return out


def summarise(results, labels):
    """Average validation/train accuracy over fits, plus test metrics, for a list of fit results."""
    out = {key: float(np.mean([r[key] for r in results])) for key in ("val_loss", "val_acc", "train_acc")}
    preds = {}
    for r in results:
        _, _, seed, fold = r["job"]
        preds.setdefault(seed, {})[fold] = r["test_pred"]
    out.update(test_metrics(preds, labels))
    return {k: float(v) for k, v in out.items()}
