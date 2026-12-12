"""Quick checks that the data loads, the split is as documented and every model runs.

    python -m unittest discover -s tests -v
"""
import unittest

import numpy as np
import torch

from gnn_vs_flat import jobs
from gnn_vs_flat.data import load
from gnn_vs_flat.features import flat_pooled
from gnn_vs_flat.models import GRAPH_MODELS, KS, SEARCH_SPACE, make_model
from gnn_vs_flat.training import split


class DataTests(unittest.TestCase):
    def setUp(self):
        self.d = load("spill_effect")

    def test_shapes(self):
        d = self.d
        self.assertEqual(d["n"], 1000)
        self.assertEqual(d["x"].shape, (1000, 14))
        self.assertEqual(d["e"].shape[1], 5)
        self.assertEqual(len(d["src"]), len(d["dst"]), len(d["e"]))
        self.assertEqual(set(np.unique(d["y"])), {0, 1, 2})

    def test_edges_are_symmetric(self):
        pairs = set(zip(self.d["src"].tolist(), self.d["dst"].tolist()))
        self.assertTrue(all((j, i) in pairs for i, j in pairs))

    def test_handover_shares_sum_to_one_per_cell(self):
        d = self.d
        totals = np.bincount(d["src"], d["w"], d["n"])
        np.testing.assert_allclose(totals, 1.0, atol=1e-4)

    def test_split_sizes(self):
        train, val, test = split(1000, seed=0, fold=0)
        self.assertEqual((len(train), len(val), len(test)), (600, 200, 200))
        self.assertEqual(len(set(train) | set(val) | set(test)), 1000)

    def test_flat_features_width(self):
        x, e = self.d["x"].shape[1], self.d["e"].shape[1]
        for k in KS:
            width = x + k * (e + x + 1) + 2 * (e + x) + 1
            self.assertEqual(flat_pooled(self.d, k).shape, (1000, width))


class ModelTests(unittest.TestCase):
    def test_every_graph_model_outputs_three_classes(self):
        inputs = jobs.make_inputs("gcn")
        for name in GRAPH_MODELS:
            hp = SEARCH_SPACE[name][0]
            model = make_model(name, hp, inputs[0].shape[1], inputs[1].shape[1]).eval()
            with torch.no_grad():
                self.assertEqual(tuple(model(*inputs).shape), (1000, 3), name)

    def test_neighbor_limit_keeps_top_k_per_cell(self):
        for k in KS:
            src = jobs.make_inputs(f"edge_attn@k{k}")[2].numpy()
            self.assertLessEqual(np.bincount(src).max(), k)


if __name__ == "__main__":
    unittest.main()
