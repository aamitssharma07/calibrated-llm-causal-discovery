import unittest

from evaluation import graph_metrics


class GraphMetricsTests(unittest.TestCase):

    def test_reversed_edge_counts_as_one_shd_operation(self):
        rows = [
            {"var_a": "A", "var_b": "B", "ground_truth": 1, "prediction_binary": 0},
            {"var_a": "B", "var_b": "A", "ground_truth": 0, "prediction_binary": 1},
        ]

        metrics = graph_metrics(rows)

        self.assertEqual(metrics["reversed_edges"], 1)
        self.assertEqual(metrics["shd"], 1)


if __name__ == "__main__":
    unittest.main()
