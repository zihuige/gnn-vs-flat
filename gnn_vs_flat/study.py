"""The experiment reported in the blog.

    python -m gnn_vs_flat.study [--models NAME ...] [--workers N] [--no-mlflow]

For every model: all configurations of its grid x 3 split seeds x 5 folds, the configuration with
the lowest VALIDATION loss chosen per (seed, fold), accuracy measured on the held-out test cells.
Then accuracy by number of neighbors, and training/inference time of the chosen configuration
(serial, one CPU thread). Writes results/summary.csv and results/predictions.npz; optionally logs
every configuration to MLflow (sqlite file mlflow.db, UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db`).
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")

import numpy as np
import torch                       # must be imported before xgboost (it provides the OpenMP runtime)

from . import jobs
from .data import fingerprint
from .models import KS, SEARCH_SPACE
from .training import FOLDS, SEEDS, split, summarise

ROOT = Path(__file__).resolve().parent.parent
ROUND1 = ["ego_mlp", "gcn", "gcn_own", "sage", "gatv2", "gatv2_edge",
          *[f"flat_{kind}_{k}+o" for kind in ("xgb", "mlp") for k in KS]]
ROUND2 = ["enc_gcn", "enc_sage", "enc_gatv2", "enc_gatv2_edge", "edge_attn"]
NEIGHBOR_LIMIT = [f"{name}@k{k}" for name in ("enc_gatv2_edge", "edge_attn") for k in KS]
ALL_MODELS = ROUND1 + ROUND2 + NEIGHBOR_LIMIT
DEGREE_BINS = {"1-6": (0, 6), "7-9": (7, 9), "10-15": (10, 15), "16+": (16, 10_000)}


def evaluate(name, pool, labels, degree):
    """Run the grid for one model; return its summary row and test predictions per seed."""
    configs = SEARCH_SPACE[jobs.base(name)]
    todo = [(name, c, s, f) for c in range(len(configs)) for s in range(SEEDS) for f in range(FOLDS)]
    results = list(pool.map(jobs.fit_one, todo, chunksize=1))
    chosen = [min((r for r in results if r["job"][2:] == (s, f)), key=lambda r: r["val_loss"])
              for s in range(SEEDS) for f in range(FOLDS)]
    row = summarise(chosen, labels)
    pred = np.zeros((SEEDS, len(labels)), int)
    for r in chosen:
        _, _, seed, fold = r["job"]
        pred[seed, split(len(labels), seed, fold)[2]] = r["test_pred"]
    for bin_name, (lo, hi) in DEGREE_BINS.items():
        cells = (degree >= lo) & (degree <= hi)
        row[f"acc_degree_{bin_name}"] = float((pred[:, cells] == labels[cells]).mean())
    per_config = [summarise([r for r in results if r["job"][1] == c], labels)["test_acc"]
                  for c in range(len(configs))]
    row.update(config_acc_min=min(per_config), config_acc_max=max(per_config), n_configs=len(configs))
    return row, pred, [r["job"][1] for r in chosen], results


def log_to_mlflow(name, results, row, labels):
    import mlflow
    configs = SEARCH_SPACE[jobs.base(name)]
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({"model": name, "label": jobs.LABEL, "data_sha1": fingerprint(), "level": "model"})
        for c, hp in enumerate(configs):
            with mlflow.start_run(run_name=f"{name}#{c}", nested=True):
                mlflow.set_tags({"model": name, "level": "config"})
                mlflow.log_params(hp)
                mlflow.log_metrics(summarise([r for r in results if r["job"][1] == c], labels))
        mlflow.log_metrics({k: v for k, v in row.items() if isinstance(v, float)})


def time_model(name, selected):
    """Mean over folds of seed 0, using the configuration selected for each fold."""
    infos = []
    for fold in range(FOLDS):
        info = {}
        jobs.run(name, selected[fold], 0, fold, info)
        infos.append(info)
    builds = []
    for _ in range(5):
        start = time.perf_counter()
        jobs.make_inputs(name)
        builds.append(time.perf_counter() - start)
    return dict(train_s=float(np.mean([i["train_s"] for i in infos])),
                infer_ms=1000 * float(np.mean([i["infer_s"] for i in infos])),
                feature_ms=1000 * float(np.median(builds)),
                size=float(np.mean([i["size"] for i in infos])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS, metavar="NAME",
                    help="models to run (default: all): " + ", ".join(ALL_MODELS))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)

    d = jobs.dataset()
    labels, degree = d["y"], np.bincount(d["src"], minlength=d["n"])
    if not args.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
        mlflow.set_experiment(f"study_{jobs.LABEL}")

    summary, predictions, selected = {}, {}, {}
    with ProcessPoolExecutor(args.workers, initializer=jobs.worker_init) as pool:
        for name in args.models:
            row, pred, selected[name], results = evaluate(name, pool, labels, degree)
            summary[name], predictions[name] = row, pred
            if not args.no_mlflow:
                log_to_mlflow(name, results, row, labels)
            print(f"{name:20s} acc={row['test_acc']:.3f} (sd {row['test_acc_sd']:.3f}) "
                  f"settings' range {row['config_acc_min']:.3f}-{row['config_acc_max']:.3f}", flush=True)
    np.savez_compressed(args.out / "predictions.npz", y=labels, degree=degree, **predictions)

    torch.set_num_threads(1)
    print("timing (serial)", flush=True)
    for name in args.models:
        if name in ROUND1 + ROUND2:
            summary[name].update(time_model(name, selected[name]))
            print(f"{name:20s} train {summary[name]['train_s']:.2f}s  predict {summary[name]['infer_ms']:.1f}ms "
                  f"+ features {summary[name]['feature_ms']:.1f}ms", flush=True)

    columns = list(summary[args.models[0]])
    with open(args.out / "summary.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["model", *columns])
        out.writerows([name, *[row.get(c, "") for c in columns]] for name, row in summary.items())
    print("wrote", args.out / "summary.csv")


if __name__ == "__main__":
    main()
