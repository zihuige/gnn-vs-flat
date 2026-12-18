# Graph models vs flat features

![visitors](https://api.visitorbadge.io/api/visitors?path=github.com%2Fzihuige%2Fgnn-vs-flat&label=visitors&countColor=%23263759)

When a prediction for a node depends only on that node and its immediate neighbors, do you need a
graph neural network, or does a flat feature table with XGBoost do the job? This repository compares
the two on a **synthetic** cellular-network dataset: for each cell, predict whether changing an
admission-control parameter on that cell alone will **degrade**, **not change** or **improve**
performance, for the cell and its neighbors.

**All data here is synthetic.** It does not represent any real network or operator, and no real data
was used. Only the comparison between models is of interest; the absolute numbers say nothing about
any actual network. The write-up is in [`docs/index.md`](docs/index.md) (published as the project's
GitHub Pages site).

## Result in one table

Test accuracy on one 1,000-cell network, 5-fold cross-validation over cells, 3 seeds (differences
under about 2 points are ties; always answering "degrade" scores 56%):

| Model | Accuracy |
|---|---|
| `edge_attn` (encoder + attention over MLP messages that see the edge) | 84% |
| GATv2 with edge features, per-cell encoder first | 81% |
| XGBoost on own cell + 9 neighbor slots + pooled remainder | 80% |
| GATv2, GraphSAGE, GCN without an encoder | 61–73% |
| Own cell only (MLP) | 68% |

Full tables, code sketches and discussion: see the write-up. Per-model numbers:
[`results/summary.csv`](results/summary.csv).

## Layout

```
data/            the synthetic dataset (see data/README.md for every column)
gnn_vs_flat/     data loading, feature construction, models, training, the experiment
scripts/         figures for the write-up
results/         summary.csv and per-cell test predictions of the reported runs
docs/            the write-up (GitHub Pages) and its images
```

| file | role |
|---|---|
| `gnn_vs_flat/data.py` | reads the CSVs; every non-key column of `nodes.csv`/`edges.csv` is a model input |
| `gnn_vs_flat/features.py` | flat layout: own cell, k neighbor slots by handover share, pooled remainder |
| `gnn_vs_flat/layers.py` | MLP, GCN, GraphSAGE, GATv2 (optionally with edge features), edge-attention layer |
| `gnn_vs_flat/models.py` | the compared models and their hyperparameter grids |
| `gnn_vs_flat/training.py` | cross-validation split, training with early stopping, metrics |
| `gnn_vs_flat/jobs.py` | one training job; builds model inputs, including the "top k neighbors" variants |
| `gnn_vs_flat/study.py` | runs everything reported in the write-up |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m gnn_vs_flat.study                    # the full experiment (about 40 minutes on 6 cores)
python -m gnn_vs_flat.study --help             # options and model names
python scripts/plot_results.py                 # charts from results/summary.csv
python scripts/plot_data.py                    # dataset figures
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse every configuration tried
```

Options of `gnn_vs_flat.study`: `--models` (subset), `--workers N` (parallel processes, about
1 GB each), `--no-mlflow`, `--out DIR`.

## Protocol

- One fixed network; 5 random folds over cells, repeated for 3 seeds. Per round, 3 folds train
  (600 cells), 1 validates (200), 1 tests (200).
- Each model has a small grid (8 to 24 settings). The setting with the lowest **validation** loss is
  chosen for each (seed, fold); test cells are never used to choose.
- Cells' neighbors' features are visible during training, including those of validation and test
  cells; their labels are not.
- Training and prediction times: the chosen setting, one CPU thread, serial.
- Reproducibility: seeds are fixed; results are deterministic on one machine, and may differ in the
  last digit across PyTorch / XGBoost versions or platforms.

## Notes and caveats

- XGBoost needs the OpenMP runtime that PyTorch ships on macOS, so `torch` is imported before
  `xgboost`.
- The per-cell encoder in the second round was added after seeing the first round's test scores;
  read that round as a diagnosis, not a blind comparison.
- One network, one label rule, no label noise. The ranking of models is the only informative part.

## License

MIT. See [LICENSE](LICENSE). The synthetic data in `data/` is covered by the same license.
