"""Check scores without downloading a model or a gallery."""

import csv
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from benchmark import NAMES
from search import build_index
from validate import (
    DATA,
    METRICS,
    OUT,
    WEIGHTS,
    archive,
    cases,
    gallery,
    summary,
    sweep,
)


def read(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


class Validation(unittest.TestCase):
    def test_sweep_direction(self):
        x = np.array(
            [[1, 0], [0.8, -0.6], [0, 1], [0, -1], [-1, 0], [0.8, 0.6]], np.float32
        )
        text = [np.array([[1, 0], [0, 1], [0.8, 0.6], [0.6, 0.8]], np.float32)]
        labels = [{16, 29}, {16}, set(), set(), set(), {16, 29}]
        rows = list(
            sweep(
                build_index(x), text, [("a dog", "a frisbee")], labels, list("abcdef")
            )
        )
        self.assertEqual(len(rows), 12)
        direct = [r for r in rows if r["method"] == "Exclusion score"]
        self.assertEqual(direct[0]["image_ids"].split()[0], "a")
        self.assertEqual(direct[-1]["image_ids"].split()[0], "b")

    def test_all_queries_and_weights(self):
        queries = cases()
        self.assertEqual(len(queries), 121)
        rows = read("rankings.csv")
        expected = {("Full sentence", ""), ("Include only", "")}
        expected.update(
            (m, str(w)) for w in WEIGHTS for m in ("Exclusion score", "Paired prompts")
        )
        counts = Counter(
            (r["subject"], r["excluded"], r["method"], r["weight"]) for r in rows
        )
        self.assertEqual(
            counts, Counter((s, e, m, w) for s, e in queries for m, w in expected)
        )
        base = {
            (r["subject"], r["excluded"]): r["image_ids"]
            for r in rows
            if r["method"] == "Include only"
        }
        for r in rows:
            self.assertEqual(len(set(r["image_ids"].split())), 5)
            self.assertLessEqual(int(r["hits"]) + int(r["violations"]), 5)
            if r["weight"] == "0.0":
                self.assertEqual(base[r["subject"], r["excluded"]], r["image_ids"])

    def test_saved_means(self):
        computed = list(summary(read("rankings.csv")))
        for actual, saved in zip(computed, read("summary.csv"), strict=True):
            self.assertEqual(actual["method"], saved["method"])
            self.assertEqual(actual["weight"], saved["weight"])
            self.assertEqual(int(saved["queries"]), 121)
            for metric in METRICS:
                self.assertAlmostEqual(actual[metric], float(saved[metric]))

    @unittest.skipUnless(
        DATA.exists(), "Run validate.py first for full annotation checks"
    )
    def test_every_result_against_labels(self):
        with archive() as z:
            names, labels = gallery(z)
        tags = {Path(n).stem: s for n, s in zip(names, labels)}
        self.assertEqual(len(tags), 5000)
        expected = {
            (s, e): sum(NAMES.index(s) in t and NAMES.index(e) not in t for t in labels)
            for s, e in cases()
        }
        for row in read("rankings.csv"):
            s, e = row["subject"], row["excluded"]
            top = [tags[key] for key in row["image_ids"].split()]
            self.assertEqual(len(top), 5)
            self.assertEqual(int(row["relevant"]), expected[s, e])
            self.assertEqual(
                int(row["violations"]), sum(NAMES.index(e) in t for t in top)
            )
            self.assertEqual(
                int(row["hits"]),
                sum(NAMES.index(s) in t and NAMES.index(e) not in t for t in top),
            )
