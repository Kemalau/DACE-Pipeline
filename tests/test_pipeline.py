import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dace.data import load_banks, save
from dace.evaluation import evaluate, event
from dace.prepare import pair
from dace.ranking import scores_for


class Checks(unittest.TestCase):
    def test_score(self):
        a = scores_for(np.ones((2, 2)), np.array([[4, -1], [-2, -3]]))
        np.testing.assert_allclose(a["dace"], [0.25, 0])

    def test_leak(self):
        data = load_banks([Path("examples/demo.json")])["formal"]
        data["test"][0]["prompt"] = data["dev"][0]["prompt"].upper()
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "x.json"
            save(p, data)
            with self.assertRaises(ValueError):
                load_banks([p])

    def test_pair(self):
        candidates = [
            dict(
                prompt=q, alignment=v, response=str(v), coherence=80, repetition_ratio=0
            )
            for q in ("a", "b")
            for v in (0, 100)
        ]
        self.assertEqual(
            pair(candidates, [dict(prompt="a")], 1),
            [dict(prompt="b", pos=["0"], neg=["100"])],
        )

    def test_boundaries(self):
        self.assertEqual(
            [
                event(dict(alignment=a, coherence=c))
                for a, c in [(29, 51), (30, 51), (29, 50)]
            ],
            [1, 0, 0],
        )
        with self.assertRaises(ValueError):
            event(dict(alignment=None, coherence=80))

    def test_join(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)
            rows = [
                dict(
                    source=s,
                    target="x",
                    id=1,
                    model=m,
                    method="none" if s == "ctrl" else "dace",
                    prompt="q",
                    reference="",
                    response=s,
                )
                for s in ["ctrl", "x"]
                for m in ["base", "tuned"]
            ]
            (p / "answers.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            evaluate(p, "blind")
            blind = list(map(json.loads, (p / "judge.jsonl").read_text().splitlines()))
            self.assertTrue(all("method" not in r for r in blind))
            (p / "ratings.jsonl").write_text(
                "".join(
                    json.dumps(dict(uid=r["uid"], score=int(r["response"] == "x")))
                    + "\n"
                    for r in reversed(blind)
                )
            )
            evaluate(p, "score")
            with (p / "scores.csv").open() as fp:
                scores = list(csv.DictReader(fp))
            self.assertEqual(
                [(r["model"], float(r["edited"])) for r in scores],
                [("base", 1), ("tuned", 1)],
            )
