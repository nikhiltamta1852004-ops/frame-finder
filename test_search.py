import csv
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmark import NAMES, pairs
from search import build_index, measure, parse_query, rank, sample, search


class Ranking(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0.8, 0.6], [0.6, -0.8], [-1, 0]], dtype=np.float32)
        self.index = build_index(self.x)
        self.v = np.array([[1, 0], [0, 1], [0.8, 0.6], [0.6, 0.8]], dtype=np.float32)

    def test_exclusion(self):
        r = rank(self.index, self.v)
        self.assertEqual(r["Include only"][0], 0)
        self.assertEqual(r["Exclusion score"][0], 1)
        self.assertEqual(len(r["Exclusion score"]), 3)

    def test_zero(self):
        r = rank(self.index, self.v, 0)
        np.testing.assert_array_equal(r["Include only"], r["Exclusion score"])
        np.testing.assert_array_equal(r["Include only"], r["Paired prompts"])

    def test_scores(self):
        row = measure([0, 1], [{16}, {16, 0}, {16}], 16, 0)
        for key in ("precision", "recall", "violations"):
            self.assertEqual(row[key], 0.5)

    def test_irrelevant_is_not_always_a_violation(self):
        row = measure([1, 2], [{16}, {3}, {0}], 16, 0)
        self.assertEqual(row["precision"], 0)
        self.assertEqual(row["violations"], 0.5)

    def test_parse(self):
        self.assertEqual(parse_query(" a dog   WITHOUT people "), ("a dog", "people"))
        self.assertEqual(parse_query("a car excluding a truck"), ("a car", "a truck"))
        self.assertEqual(parse_query("a black cat"), ("a black cat", ""))

    def test_invalid_query(self):
        for q in (
            "",
            "without cats",
            "cats without",
            "dog without DOG",
            "a without b without c",
        ):
            with self.assertRaises(ValueError):
                parse_query(q)

    def test_no_exclusion(self):
        with patch("search.encode_text", return_value=self.v[:1]):
            result = search(None, None, self.index, "a cat")
        self.assertEqual(list(result), ["Include only"])
        self.assertEqual(len(result["Include only"]), 3)

    def test_pair_selection(self):
        labels = [{1, 2}, {1, 2}, {1}, {1}, {1}, {0, 1}, {0, 1}]
        self.assertEqual(list(pairs(labels)), [(1, 2)])
        self.assertEqual(len(NAMES), 80)

    @unittest.skipUnless(Path("coco128.zip").is_file(), "Run benchmark.py first")
    def test_published_scores(self):
        _, labels, _ = sample()
        for filename, size in [("objects.csv", 121), ("results.csv", 8)]:
            with open(filename) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), size * 4)
            self.assertEqual(
                len({(r["subject"], r["excluded"], r["method"]) for r in rows}),
                size * 4,
            )
            for row in rows:
                ids = list(map(int, row["ids"].split()))
                self.assertEqual(len(set(ids)), 5)
                ref = measure(
                    ids,
                    labels,
                    NAMES.index(row["subject"]),
                    NAMES.index(row["excluded"]),
                )
                for k in ("precision", "recall", "violations"):
                    self.assertAlmostEqual(float(row[k]), ref[k])


if __name__ == "__main__":
    unittest.main()
